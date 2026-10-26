//! Clamp outbound image dimensions before sending a request to a provider.
//!
//! Anthropic's Messages API enforces a per-image pixel cap that depends on how
//! many images the request carries:
//!
//! | images in request | max edge per image |
//! | ------------------ | ------------------ |
//! | `> 20`             | `2000px`           |
//! | `<= 20`            | `8000px`           |
//!
//! jcode previously only enforced a 20 MB byte cap when reading images and
//! never clamped pixel dimensions, so a session that accumulated more than ~20
//! large screenshots would fail on resume with:
//!
//! ```text
//! image dimensions exceed max allowed size for many-image requests: 2000 pixels
//! ```
//!
//! This module downscales oversized images (preserving aspect ratio) so the
//! request stays within provider per-image limits. The clamp runs at the
//! `MultiProvider` chokepoint, so every provider benefits and the limits only
//! ever shrink genuinely oversized images. See issue #381.
//!
//! Separately from pixel dimensions, Anthropic also rejects any single image
//! whose **base64 payload** exceeds 10 MB, regardless of how many images the
//! request carries:
//!
//! ```text
//! image exceeds 10 MB maximum: 24621232 bytes > 10485760 bytes
//! ```
//!
//! A screenshot can stay well under the pixel cap yet still blow past this byte
//! cap (e.g. a large, high-detail PNG). When that happens we re-encode the
//! image as JPEG and progressively downscale it until its base64 payload fits
//! within budget.

use base64::Engine as _;
use jcode_message_types::{ContentBlock, Message};

use crate::image_normalize::{normalize_image_bytes, sniff_provider_media_type};

/// Prefix of the label the agent emits after an image attached to a tool
/// result (see `agent::tools`). Folded together with an omitted image.
const TOOL_IMAGE_LABEL_PREFIX: &str = "[Attached image associated with the preceding tool result: ";

/// Replace the image at `index` with a textual `marker`.
///
/// When the image belongs to a tool result (the block before it is a
/// `ToolResult`), the marker and any trailing image label are folded into that
/// result's text instead of becoming sibling text blocks. Anthropic requires
/// the results of a parallel tool-call turn to be contiguous, so a stray text
/// block between them would itself break the request.
///
/// Returns the index of the next block to examine.
fn omit_image_block(content: &mut Vec<ContentBlock>, index: usize, marker: String) -> usize {
    let folds_into_tool_result =
        index > 0 && matches!(content[index - 1], ContentBlock::ToolResult { .. });
    if !folds_into_tool_result {
        content[index] = ContentBlock::Text {
            text: marker,
            cache_control: None,
        };
        return index + 1;
    }
    content.remove(index);
    let mut note = marker;
    if let Some(ContentBlock::Text { text, .. }) = content.get(index)
        && text.starts_with(TOOL_IMAGE_LABEL_PREFIX)
    {
        note.push('\n');
        note.push_str(text);
        content.remove(index);
    }
    if let ContentBlock::ToolResult {
        content: result, ..
    } = &mut content[index - 1]
    {
        if !result.is_empty() {
            result.push('\n');
        }
        result.push_str(&note);
    }
    index
}

/// Build a request-safe copy of `messages` when the selected provider/model
/// cannot accept image input. Replacing each image with a small textual marker
/// preserves message and tool-call ordering while ensuring no encoded image
/// data reaches a text-only provider. Returns `None` when no rewrite is needed
/// so vision-capable and image-free requests avoid cloning their history.
pub(crate) fn filter_unsupported_outbound_images(
    messages: &[Message],
    supports_image_input: bool,
) -> Option<Vec<Message>> {
    if supports_image_input
        || !messages
            .iter()
            .flat_map(|message| message.content.iter())
            .any(|block| matches!(block, ContentBlock::Image { .. }))
    {
        return None;
    }

    let mut filtered = messages.to_vec();
    for message in &mut filtered {
        let mut index = 0;
        while index < message.content.len() {
            if let ContentBlock::Image { media_type, .. } = &message.content[index] {
                let marker = format!(
                    "[Image omitted: this provider/model does not support image input; media_type={media_type}]"
                );
                index = omit_image_block(&mut message.content, index, marker);
                continue;
            }
            index += 1;
        }
    }
    Some(filtered)
}

/// Max edge (px) allowed when a request carries more than this many images.
const MANY_IMAGE_THRESHOLD: usize = 20;
/// Per-image max edge when a request carries `> MANY_IMAGE_THRESHOLD` images.
const MANY_IMAGE_MAX_EDGE: u32 = 2000;
/// Per-image max edge when a request carries `<= MANY_IMAGE_THRESHOLD` images.
const FEW_IMAGE_MAX_EDGE: u32 = 8000;
/// Hard per-image base64 byte cap enforced by Anthropic's Messages API. Any
/// single image whose base64 string is larger than this is rejected outright.
const IMAGE_BASE64_BYTE_LIMIT: usize = 10 * 1024 * 1024;
/// Target base64 size we re-encode oversized images down to. Kept a little
/// under the hard limit so we always land safely inside the cap.
const IMAGE_BASE64_BYTE_TARGET: usize = 9 * 1024 * 1024;

/// Total base64 payload all images in one request may carry.
///
/// Per-image limits are not enough: a request replaying a handful of page-sized
/// PNG crops stays under both the pixel and the per-image byte cap and still
/// gets answered with a silently truncated stream. A request carrying two
/// 5-6 MB base64 crops (10.9 MB total) makes Command Code spend ~45s on the
/// turn and then close the connection with no event, no usage and no finish
/// event, twice in a row; the same request with one 6.4 MB crop answers
/// normally.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestImageBudget {
    /// Payload the budget pass aims for. Every image is re-encoded to its
    /// proportional share of this, so one sweep lands the request on target.
    pub target: usize,
    /// Payload above which whole (oldest) images are dropped instead of shrunk
    /// further. Set to the largest total measured to be answered normally, so a
    /// request between `target` and `hard` is still sent as-is rather than
    /// losing content for a rounding-sized overshoot.
    pub hard: usize,
}

/// Budget for routes whose upstream request limit is unknown (openai-compatible
/// proxies, custom endpoints). Measured: 6.4 MB of inline image base64 is
/// answered normally, 10.9 MB is silently truncated, so 4 MB leaves headroom
/// for the text prompt next to the images while 6 MB is the proven-good ceiling.
pub(crate) const DEFAULT_REQUEST_IMAGE_BUDGET: RequestImageBudget = RequestImageBudget {
    target: 4 * 1024 * 1024,
    hard: 6 * 1024 * 1024,
};

/// Budget for providers with documented, generous request limits (Anthropic:
/// 5 MB per image, 32 MB per request). Re-encoding to JPEG there would trade
/// screenshot legibility for headroom the provider does not need.
pub(crate) const PERMISSIVE_REQUEST_IMAGE_BUDGET: RequestImageBudget = RequestImageBudget {
    target: 20 * 1024 * 1024,
    hard: 24 * 1024 * 1024,
};

/// Floor for one image while the request budget is being enforced. Below this
/// the model cannot read the image anyway, so spending the budget elsewhere is
/// pointless.
const IMAGE_REQUEST_PER_IMAGE_FLOOR: usize = 256 * 1024;

/// Inspect `messages` and, if any `ContentBlock::Image` exceeds the per-image
/// edge limit implied by the total image count, the per-image base64 byte cap,
/// or the aggregate request budget, return a clamped clone of the messages.
/// Returns `None` when no downscaling is required so the common path avoids
/// cloning the (potentially large) message vector.
///
/// The production call site is the provider chokepoint, which knows the active
/// provider and therefore picks its own budget; the default-budget shorthand
/// below exists for the test suite.
pub(crate) fn clamp_outbound_images_with_budget(
    messages: &[Message],
    request_budget: RequestImageBudget,
) -> Option<Vec<Message>> {
    let image_count = messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter(|b| matches!(b, ContentBlock::Image { .. }))
        .count();
    if image_count == 0 {
        return None;
    }

    let max_edge = if image_count > MANY_IMAGE_THRESHOLD {
        MANY_IMAGE_MAX_EDGE
    } else {
        FEW_IMAGE_MAX_EDGE
    };

    // Cheap pre-scan: the base64 byte check is just a string length, the
    // dimension probe is header-only, and the media-type sniff only reads a
    // handful of magic bytes. Only do the expensive decode/clone when at least
    // one image actually exceeds a limit, the request as a whole exceeds the
    // aggregate image budget, or an image carries a mismatched media type.
    let total_image_b64: usize = messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|b| match b {
            ContentBlock::Image { data, .. } => Some(data.len()),
            _ => None,
        })
        .sum();
    let needs_change = total_image_b64 > request_budget.target
        || messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::Image { media_type, data } => Some((media_type, data)),
                _ => None,
            })
            .any(|(media_type, data)| {
                data.len() > IMAGE_BASE64_BYTE_LIMIT
                    || image_exceeds_edge(data, max_edge)
                    || format_needs_fix(media_type, data)
            });
    if !needs_change {
        return None;
    }

    let mut clamped = messages.to_vec();
    let mut changed = false;
    for message in &mut clamped {
        let mut index = 0;
        while index < message.content.len() {
            if let ContentBlock::Image { media_type, data } = &mut message.content[index] {
                // Formats no provider accepts (BMP, ICO, TIFF, HEIC, ...) are
                // converted to PNG when possible and otherwise replaced by a
                // text marker. This only rewrites the request copy, so it also
                // un-sticks sessions whose history already holds such an image
                // (#1712).
                match ensure_provider_format(media_type, data) {
                    Ok(converted) => changed |= converted,
                    Err(reason) => {
                        let marker = format!("[Image omitted: {media_type} {reason}]");
                        index = omit_image_block(&mut message.content, index, marker);
                        changed = true;
                        continue;
                    }
                }
                // Correct a mismatched label first (e.g. JPEG bytes tagged as
                // `image/png`) so downstream re-encoding decisions and the wire
                // payload agree. Providers reject a request outright when the
                // declared media type disagrees with the image's magic bytes.
                if reconcile_media_type(media_type, data) {
                    changed = true;
                }
                if clamp_image_block(media_type, data, max_edge) {
                    changed = true;
                }
            }
            index += 1;
        }
    }

    // Per-image limits do not bound the request as a whole; enforce the total
    // budget last so it sees the already-clamped payloads.
    changed |= enforce_request_image_budget(&mut clamped, request_budget);

    changed.then_some(clamped)
}

/// Bring the request's combined image payload within `budget.target`. Returns
/// `true` when anything was rewritten.
///
/// This is the only guard against a request that is legal per image but too
/// large in aggregate, which the upstream answers with a silently truncated
/// stream rather than an error.
///
/// Two stages:
///
/// 1. One sweep re-encodes every image to its proportional share of the target.
///    Proportional shares matter: charging the whole excess to the largest
///    image would collapse a page crop to the floor, while its share usually
///    fits after a JPEG re-encode at the **original dimensions**, which keeps
///    text readable for OCR. Computing all shares against the original total
///    lands the request on target in a single sweep, regardless of image count.
/// 2. If the floor stops the sweep from reaching the target (many screenshots
///    in one request), the oldest images are dropped with a marker instead of
///    being squeezed into unreadable thumbnails: the recent context is what the
///    model needs, and one marker says plainly what was removed.
fn enforce_request_image_budget(messages: &mut [Message], budget: RequestImageBudget) -> bool {
    let total: usize = messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|b| match b {
            ContentBlock::Image { data, .. } => Some(data.len()),
            _ => None,
        })
        .sum();
    if total <= budget.target {
        return false;
    }

    // Collect first: every share is computed against the pre-sweep total.
    let mut images = Vec::new();
    for (message_index, message) in messages.iter().enumerate() {
        for (block_index, block) in message.content.iter().enumerate() {
            if let ContentBlock::Image { data, .. } = block {
                images.push((message_index, block_index, data.len()));
            }
        }
    }

    let mut changed = false;
    let mut shrunk = 0usize;
    let mut after_shrink = total;
    for (message_index, block_index, len) in images {
        // Proportional share of the target, floored so an image is never
        // destroyed, and capped one byte under the current size so a rewrite
        // always makes progress.
        let share = (budget.target as u128 * len as u128 / total as u128) as usize;
        let target = share
            .max(IMAGE_REQUEST_PER_IMAGE_FLOOR)
            .min(len.saturating_sub(1));
        if len <= IMAGE_REQUEST_PER_IMAGE_FLOOR || target >= len {
            continue;
        }
        let ContentBlock::Image { media_type, data } =
            &mut messages[message_index].content[block_index]
        else {
            continue;
        };
        let Some(bytes) = decode_b64(data) else {
            continue;
        };
        let Ok(img) = image::load_from_memory(&bytes) else {
            continue;
        };
        let Some(encoded) = encode_within_byte_budget(&img, target) else {
            continue;
        };
        if encoded.len() >= data.len() {
            continue;
        }
        after_shrink = after_shrink - data.len() + encoded.len();
        *media_type = "image/jpeg".to_string();
        *data = encoded;
        shrunk += 1;
        changed = true;
    }

    if shrunk > 0 {
        crate::logging::debug(&format!(
            "image request budget: re-encoded {shrunk} image(s) to fit, {total} -> {after_shrink} base64 bytes (target {}, hard {})",
            budget.target, budget.hard
        ));
    }

    // Between the target and the hard ceiling the request is still answerable,
    // so leave it alone rather than dropping content over a small overshoot.
    if after_shrink <= budget.hard {
        return changed;
    }

    // Still over the proven-good ceiling: the floor is binding, so content has
    // to go. Drop the oldest images first, one at a time, until the rest fits.
    let mut remaining = after_shrink;
    let mut omitted = 0usize;
    let mut message_index = 0;
    while message_index < messages.len() && remaining > budget.target {
        let mut block_index = 0;
        while block_index < messages[message_index].content.len() && remaining > budget.target {
            let Some(len) = (match &messages[message_index].content[block_index] {
                ContentBlock::Image { data, .. } => Some(data.len()),
                _ => None,
            }) else {
                block_index += 1;
                continue;
            };
            let marker = format!(
                "[Image omitted: the request already carries {} MB of images and this one was dropped to fit the upstream limit. Re-read or re-paste it if you still need it.]",
                remaining / (1024 * 1024)
            );
            omit_image_block(&mut messages[message_index].content, block_index, marker);
            remaining = remaining.saturating_sub(len);
            omitted += 1;
            changed = true;
            // `omit_image_block` may fold two blocks away, so re-examine this
            // index instead of advancing past whatever moved into it.
        }
        message_index += 1;
    }

    if omitted > 0 {
        crate::logging::warn(&format!(
            "image request budget: dropped the {omitted} oldest image(s), {} -> {remaining} base64 bytes, because shrinking alone could not reach the {}-byte target",
            total, budget.target
        ));
    }

    changed
}

/// True when the block cannot go on the wire as-is: the payload is not valid
/// base64, its bytes are not a provider-accepted format, or the declared
/// `media_type` disagrees with the magic bytes.
fn format_needs_fix(media_type: &str, data_b64: &str) -> bool {
    let Some(bytes) = decode_b64(data_b64) else {
        return true;
    };
    match sniff_provider_media_type(&bytes) {
        Some(actual) => !media_type.eq_ignore_ascii_case(actual),
        None => true,
    }
}

/// Make sure the payload is a provider-accepted format. Returns `Ok(true)` when
/// it was converted (to PNG), `Ok(false)` when it already was, and `Err` with a
/// reason when it cannot be sent at all.
fn ensure_provider_format(media_type: &mut String, data: &mut String) -> Result<bool, String> {
    let Some(bytes) = decode_b64(data) else {
        return Err("data is not valid base64, so it cannot be sent to the model".into());
    };
    if sniff_provider_media_type(&bytes).is_some() {
        return Ok(false);
    }
    let image = normalize_image_bytes(bytes)?;
    *media_type = image.media_type.to_string();
    *data = base64::engine::general_purpose::STANDARD.encode(&image.data);
    Ok(true)
}

/// Rewrite `media_type` to match the payload's magic bytes when they disagree.
/// Returns `true` only when the label was actually corrected.
fn reconcile_media_type(media_type: &mut String, data_b64: &str) -> bool {
    let Some(bytes) = decode_b64(data_b64) else {
        return false;
    };
    match sniff_provider_media_type(&bytes) {
        Some(actual) if !media_type.eq_ignore_ascii_case(actual) => {
            *media_type = actual.to_string();
            true
        }
        _ => false,
    }
}

/// Return true when the base64-encoded image's larger edge exceeds `max_edge`,
/// using a cheap header-only dimension probe. When the dimensions cannot be
/// determined cheaply, returns true so the full decode path can make the final
/// decision (and skip re-encoding if it turns out to be within limits).
fn image_exceeds_edge(data_b64: &str, max_edge: u32) -> bool {
    match decode_b64(data_b64) {
        Some(bytes) => match probe_dimensions(&bytes) {
            Some((w, h)) => w > max_edge || h > max_edge,
            // Unknown format/dimensions: let the decode path decide.
            None => true,
        },
        None => false,
    }
}

/// Clamp a single image block in place so it satisfies both the per-image edge
/// limit and the per-image base64 byte cap. Updates `media_type`/`data` and
/// returns `true` only when the image was actually rewritten; returns `false`
/// (leaving the block untouched) when no change is needed or the image cannot be
/// processed.
fn clamp_image_block(media_type: &mut String, data: &mut String, max_edge: u32) -> bool {
    let probe_exceeds_edge = image_exceeds_edge(data, max_edge);
    let exceeds_bytes = data.len() > IMAGE_BASE64_BYTE_LIMIT;
    if !probe_exceeds_edge && !exceeds_bytes {
        return false;
    }

    let Some(bytes) = decode_b64(data) else {
        return false;
    };
    let Ok(img) = image::load_from_memory(&bytes) else {
        return false;
    };

    let (w, h) = (img.width(), img.height());
    let exceeds_edge = w > max_edge || h > max_edge;
    // The header probe is conservative (it reports unknown formats as "too
    // large"); bail out cheaply once we know the real dimensions are fine and
    // the byte budget is satisfied.
    if !exceeds_edge && !exceeds_bytes {
        return false;
    }

    // Stage 1: clamp pixel dimensions. `resize` preserves aspect ratio.
    let img = if exceeds_edge {
        img.resize(max_edge, max_edge, image::imageops::FilterType::Lanczos3)
    } else {
        img
    };

    // Stage 2: enforce the byte budget. When the payload is too large we
    // re-encode as JPEG (far smaller than PNG for screenshots/photos) and
    // progressively downscale until it fits.
    if exceeds_bytes {
        if let Some(encoded) = encode_within_byte_budget(&img, IMAGE_BASE64_BYTE_TARGET) {
            *media_type = "image/jpeg".to_string();
            *data = encoded;
            return true;
        }
        return false;
    }

    // Edge-only clamp: re-encode in the original format at the reduced size.
    match encode_same_format(media_type, &img) {
        Some(encoded) => {
            *data = encoded;
            true
        }
        None => false,
    }
}

/// Re-encode `img` in the format implied by `media_type` (JPEG for
/// jpeg/jpg, PNG otherwise) and return the base64 payload.
fn encode_same_format(media_type: &str, img: &image::DynamicImage) -> Option<String> {
    let format = if media_type.eq_ignore_ascii_case("image/jpeg")
        || media_type.eq_ignore_ascii_case("image/jpg")
    {
        image::ImageFormat::Jpeg
    } else {
        image::ImageFormat::Png
    };

    let mut out = std::io::Cursor::new(Vec::new());
    if format == image::ImageFormat::Jpeg {
        // JPEG cannot encode an alpha channel; flatten to RGB first.
        image::DynamicImage::ImageRgb8(img.to_rgb8())
            .write_to(&mut out, format)
            .ok()?;
    } else {
        img.write_to(&mut out, format).ok()?;
    }
    Some(base64::engine::general_purpose::STANDARD.encode(out.into_inner()))
}

/// Encode `img` as JPEG, shrinking it until the resulting base64 payload is
/// `<= target_b64_bytes`. Returns `None` if it cannot be brought under budget.
fn encode_within_byte_budget(img: &image::DynamicImage, target_b64_bytes: usize) -> Option<String> {
    let mut current = img.clone();
    for _ in 0..10 {
        let raw = encode_jpeg(&current)?;
        if base64_len(raw.len()) <= target_b64_bytes {
            return Some(base64::engine::general_purpose::STANDARD.encode(raw));
        }

        // base64 length tracks encoded bytes, which scale roughly with pixel
        // area, so shrink each edge by ~sqrt(target / current). Clamp the ratio
        // so we always make progress without overshooting to a 1px thumbnail.
        let ratio = (target_b64_bytes as f64 / base64_len(raw.len()) as f64)
            .sqrt()
            .clamp(0.1, 0.9);
        let nw = ((current.width() as f64 * ratio).round() as u32).max(1);
        let nh = ((current.height() as f64 * ratio).round() as u32).max(1);
        if nw == current.width() && nh == current.height() {
            break;
        }
        current = current.resize(nw, nh, image::imageops::FilterType::Triangle);
    }

    // Final check at the smallest size reached.
    let raw = encode_jpeg(&current)?;
    (base64_len(raw.len()) <= target_b64_bytes)
        .then(|| base64::engine::general_purpose::STANDARD.encode(raw))
}

/// Encode an image as JPEG bytes (flattening any alpha channel to RGB).
fn encode_jpeg(img: &image::DynamicImage) -> Option<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img.to_rgb8())
        .write_to(&mut out, image::ImageFormat::Jpeg)
        .ok()?;
    Some(out.into_inner())
}

/// Length of the standard base64 encoding (with padding) of `n` raw bytes.
fn base64_len(n: usize) -> usize {
    n.div_ceil(3) * 4
}

fn decode_b64(data_b64: &str) -> Option<Vec<u8>> {
    base64::engine::general_purpose::STANDARD
        .decode(data_b64.trim())
        .ok()
}

/// Cheap header-only dimension probe for PNG/JPEG/GIF, mirroring the probe used
/// when reading images. Returns `None` for unknown formats.
fn probe_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    // PNG: signature + IHDR chunk.
    if data.len() > 24 && &data[0..8] == b"\x89PNG\r\n\x1a\n" {
        let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
        return Some((width, height));
    }

    // JPEG: scan for SOF0/SOF2 markers.
    if data.len() > 2 && data[0] == 0xFF && data[1] == 0xD8 {
        let mut i = 2;
        while i + 9 < data.len() {
            if data[i] != 0xFF {
                i += 1;
                continue;
            }
            let marker = data[i + 1];
            if marker == 0xC0 || marker == 0xC2 {
                let height = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                let width = u16::from_be_bytes([data[i + 7], data[i + 8]]) as u32;
                return Some((width, height));
            }
            if i + 3 < data.len() {
                let len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
                i += 2 + len;
            } else {
                break;
            }
        }
    }

    // GIF: header carries dimensions directly.
    if data.len() > 10 && (&data[0..6] == b"GIF87a" || &data[0..6] == b"GIF89a") {
        let width = u16::from_le_bytes([data[6], data[7]]) as u32;
        let height = u16::from_le_bytes([data[8], data[9]]) as u32;
        return Some((width, height));
    }

    None
}

/// Test-only shorthand for the unknown-upstream default budget, which is the
/// behaviour every pre-existing test in this module was written against.
#[cfg(test)]
fn clamp_outbound_images(messages: &[Message]) -> Option<Vec<Message>> {
    clamp_outbound_images_with_budget(messages, DEFAULT_REQUEST_IMAGE_BUDGET)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, RgbImage};
    use jcode_message_types::Role;

    fn encode_png(w: u32, h: u32) -> String {
        let img = RgbImage::from_pixel(w, h, image::Rgb([10, 20, 30]));
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, ImageFormat::Png)
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(out.into_inner())
    }

    /// Encode a high-entropy (noise) PNG so the payload barely compresses and
    /// reliably exceeds the per-image base64 byte cap. Solid-color PNGs compress
    /// to a few KB and cannot exercise the byte path.
    fn encode_noise_png(w: u32, h: u32) -> String {
        let mut img = RgbImage::new(w, h);
        // Simple deterministic LCG so the test is reproducible.
        let mut state: u32 = 0x1234_5678;
        for pixel in img.pixels_mut() {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            };
            *pixel = image::Rgb([next(), next(), next()]);
        }
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, ImageFormat::Png)
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(out.into_inner())
    }

    fn image_message(data: String) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::Image {
                media_type: "image/png".to_string(),
                data,
            }],
            timestamp: None,
            tool_duration_ms: None,
        }
    }

    fn image_message_with(media_type: &str, data: String) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::Image {
                media_type: media_type.to_string(),
                data,
            }],
            timestamp: None,
            tool_duration_ms: None,
        }
    }

    fn encode_jpeg_b64(w: u32, h: u32) -> String {
        let img = RgbImage::from_pixel(w, h, image::Rgb([200, 100, 50]));
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, ImageFormat::Jpeg)
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(out.into_inner())
    }

    fn dims(data_b64: &str) -> (u32, u32) {
        let bytes = decode_b64(data_b64).unwrap();
        let img = image::load_from_memory(&bytes).unwrap();
        (img.width(), img.height())
    }

    #[test]
    fn no_images_returns_none() {
        let messages = vec![Message::user("hello")];
        assert!(clamp_outbound_images(&messages).is_none());
    }

    #[test]
    fn text_only_provider_history_replaces_images_before_request() {
        let mut message = image_message("encoded-image-data".to_string());
        message.content.push(ContentBlock::Text {
            text: "keep this text".to_string(),
            cache_control: None,
        });
        let messages = vec![message];

        let filtered = filter_unsupported_outbound_images(&messages, false)
            .expect("text-only requests containing images must be rewritten");

        assert!(filtered.iter().all(|message| {
            message
                .content
                .iter()
                .all(|block| !matches!(block, ContentBlock::Image { .. }))
        }));
        assert!(matches!(
            &filtered[0].content[0],
            ContentBlock::Text { text, .. }
                if text == "[Image omitted: this provider/model does not support image input; media_type=image/png]"
        ));
        assert!(matches!(
            &filtered[0].content[1],
            ContentBlock::Text { text, .. } if text == "keep this text"
        ));
        assert!(matches!(
            &messages[0].content[0],
            ContentBlock::Image { data, .. } if data == "encoded-image-data"
        ));
    }

    #[test]
    fn image_capable_provider_history_is_not_rewritten() {
        let messages = vec![image_message("encoded-image-data".to_string())];

        assert!(filter_unsupported_outbound_images(&messages, true).is_none());
        assert!(matches!(
            &messages[0].content[0],
            ContentBlock::Image { data, .. } if data == "encoded-image-data"
        ));
    }

    #[test]
    fn text_only_image_free_history_is_not_cloned() {
        let messages = vec![Message::user("hello")];
        assert!(filter_unsupported_outbound_images(&messages, false).is_none());
    }

    #[test]
    fn within_limits_returns_none() {
        let messages = vec![image_message(encode_png(100, 100))];
        assert!(clamp_outbound_images(&messages).is_none());
    }

    #[test]
    fn single_large_image_uses_few_image_limit() {
        // One image, larger than the many-image cap (2000) but under the
        // few-image cap (8000): must NOT be downscaled.
        let messages = vec![image_message(encode_png(3000, 1000))];
        assert!(clamp_outbound_images(&messages).is_none());
    }

    #[test]
    fn many_images_clamp_to_2000() {
        // 21 images, each 2500px wide -> exceeds the many-image 2000px cap.
        let messages: Vec<Message> = (0..21)
            .map(|_| image_message(encode_png(2500, 1250)))
            .collect();
        let clamped = clamp_outbound_images(&messages).expect("should clamp many oversized images");
        for m in &clamped {
            if let ContentBlock::Image { data, .. } = &m.content[0] {
                let (w, h) = dims(data);
                assert!(w <= 2000 && h <= 2000, "image not clamped: {w}x{h}");
                // Aspect ratio preserved (2:1).
                assert_eq!(w, 2000);
                assert_eq!(h, 1000);
            }
        }
    }

    #[test]
    fn few_images_clamp_to_8000() {
        let messages = vec![image_message(encode_png(9000, 3000))];
        let clamped = clamp_outbound_images(&messages).expect("should clamp oversized image");
        if let ContentBlock::Image { data, .. } = &clamped[0].content[0] {
            let (w, h) = dims(data);
            assert!(w <= 8000 && h <= 8000);
            assert_eq!(w, 8000);
            // 9000x3000 -> 8000 wide, height rounds to nearest.
            assert!((2666..=2667).contains(&h), "unexpected height {h}");
        }
    }

    #[test]
    fn oversized_base64_image_is_reencoded_under_byte_cap() {
        // A 2000x2000 noise PNG stays well within the per-image *pixel* caps
        // but its base64 payload blows past the 10 MB per-image byte cap.
        let data = encode_noise_png(2000, 2000);
        assert!(
            data.len() > IMAGE_BASE64_BYTE_LIMIT,
            "test image base64 ({} bytes) should exceed the byte cap",
            data.len()
        );

        let messages = vec![image_message(data)];
        let clamped =
            clamp_outbound_images(&messages).expect("oversized base64 image should be clamped");
        match &clamped[0].content[0] {
            ContentBlock::Image { media_type, data } => {
                assert!(
                    data.len() <= IMAGE_BASE64_BYTE_LIMIT,
                    "clamped image base64 ({} bytes) must fit within the byte cap",
                    data.len()
                );
                // Re-encoded as JPEG to hit the smaller payload.
                assert_eq!(media_type, "image/jpeg");
                // Still decodable and within pixel limits.
                let (w, h) = dims(data);
                assert!(w <= 2000 && h <= 2000, "unexpected dims {w}x{h}");
            }
            other => panic!("expected image block, got {other:?}"),
        }
    }

    #[test]
    fn jpeg_bytes_mislabeled_as_png_are_relabeled() {
        // The exact production failure: JPEG payload declared as image/png.
        // Anthropic rejects this with a 400 unless we reconcile the label.
        let data = encode_jpeg_b64(64, 64);
        let messages = vec![image_message_with("image/png", data.clone())];
        let fixed = clamp_outbound_images(&messages).expect("mislabeled image should be corrected");
        match &fixed[0].content[0] {
            ContentBlock::Image {
                media_type,
                data: out,
            } => {
                assert_eq!(media_type, "image/jpeg", "label must match JPEG bytes");
                // Bytes are left untouched, only the label changes.
                assert_eq!(out, &data);
            }
            other => panic!("expected image block, got {other:?}"),
        }
    }

    #[test]
    fn png_bytes_mislabeled_as_jpeg_are_relabeled() {
        let data = encode_png(64, 64);
        let messages = vec![image_message_with("image/jpeg", data.clone())];
        let fixed = clamp_outbound_images(&messages).expect("mislabeled image should be corrected");
        match &fixed[0].content[0] {
            ContentBlock::Image {
                media_type,
                data: out,
            } => {
                assert_eq!(media_type, "image/png");
                assert_eq!(out, &data);
            }
            other => panic!("expected image block, got {other:?}"),
        }
    }

    #[test]
    fn correctly_labeled_image_is_not_touched() {
        let data = encode_jpeg_b64(64, 64);
        let messages = vec![image_message_with("image/jpeg", data)];
        assert!(
            clamp_outbound_images(&messages).is_none(),
            "correctly labeled small image must not trigger a clone"
        );
    }

    #[test]
    fn media_type_match_is_case_insensitive() {
        let data = encode_png(32, 32);
        // Upper-case label for the same PNG bytes: must be treated as a match.
        let messages = vec![image_message_with("IMAGE/PNG", data)];
        assert!(
            clamp_outbound_images(&messages).is_none(),
            "case-insensitive label match must not be rewritten"
        );
    }

    #[test]
    fn sniff_detects_common_formats() {
        assert_eq!(
            sniff_provider_media_type(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0]),
            Some("image/png")
        );
        assert_eq!(
            sniff_provider_media_type(&[0xFF, 0xD8, 0xFF, 0xE0]),
            Some("image/jpeg")
        );
        assert_eq!(sniff_provider_media_type(b"GIF89a....."), Some("image/gif"));
        assert_eq!(
            sniff_provider_media_type(b"RIFF\0\0\0\0WEBP...."),
            Some("image/webp")
        );
        assert_eq!(sniff_provider_media_type(b"not an image"), None);
    }

    fn bmp_b64() -> String {
        let img = RgbImage::from_pixel(4, 4, image::Rgb([200, 10, 10]));
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, ImageFormat::Bmp)
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(out.into_inner())
    }

    fn tool_result_block(id: &str, content: &str) -> ContentBlock {
        ContentBlock::ToolResult {
            tool_use_id: id.to_string(),
            content: content.to_string(),
            is_error: None,
        }
    }

    /// #1712: a persisted `image/bmp` block must be converted before it reaches
    /// the wire, which also recovers sessions already holding one.
    #[test]
    fn bmp_block_is_converted_to_png() {
        let messages = vec![image_message_with("image/bmp", bmp_b64())];
        let out = clamp_outbound_images(&messages).expect("bmp must be rewritten");
        let ContentBlock::Image { media_type, data } = &out[0].content[0] else {
            panic!("expected image block");
        };
        assert_eq!(media_type, "image/png");
        let bytes = decode_b64(data).unwrap();
        assert_eq!(sniff_provider_media_type(&bytes), Some("image/png"));
        assert_eq!(dims(data), (4, 4));
    }

    /// TIFF bytes behind a `.png` label must not go out as `image/png`.
    #[test]
    fn tiff_bytes_labelled_png_are_converted() {
        let img = RgbImage::from_pixel(3, 3, image::Rgb([1, 2, 3]));
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, ImageFormat::Tiff)
            .unwrap();
        let data = base64::engine::general_purpose::STANDARD.encode(out.into_inner());
        let messages = vec![image_message_with("image/png", data)];
        let out = clamp_outbound_images(&messages).expect("tiff must be rewritten");
        let ContentBlock::Image { media_type, data } = &out[0].content[0] else {
            panic!("expected image block");
        };
        assert_eq!(media_type, "image/png");
        assert_eq!(
            sniff_provider_media_type(&decode_b64(data).unwrap()),
            Some("image/png")
        );
    }

    /// An undecodable image inside a tool result becomes a note folded into
    /// that result, keeping parallel tool results contiguous.
    #[test]
    fn undecodable_tool_image_folds_marker_into_tool_result() {
        let mut heic = vec![0, 0, 0, 24];
        heic.extend_from_slice(b"ftypheic");
        heic.extend_from_slice(&[0; 16]);
        let heic = base64::engine::general_purpose::STANDARD.encode(heic);
        let messages = vec![Message {
            role: Role::User,
            content: vec![
                tool_result_block("toolu_1", "Image: x.heic"),
                ContentBlock::Image {
                    media_type: "image/heic".into(),
                    data: heic,
                },
                ContentBlock::Text {
                    text: format!("{TOOL_IMAGE_LABEL_PREFIX}x.heic]"),
                    cache_control: None,
                },
                tool_result_block("toolu_2", "second"),
            ],
            timestamp: None,
            tool_duration_ms: None,
        }];
        let out = clamp_outbound_images(&messages).expect("heic must be rewritten");
        let content = &out[0].content;
        assert_eq!(content.len(), 2, "tool results must stay contiguous");
        let ContentBlock::ToolResult { content: first, .. } = &content[0] else {
            panic!("expected tool result");
        };
        assert!(first.starts_with("Image: x.heic\n[Image omitted: image/heic HEIC"));
        assert!(first.contains(TOOL_IMAGE_LABEL_PREFIX));
        assert!(matches!(
            &content[1],
            ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == "toolu_2"
        ));
    }

    #[test]
    fn invalid_base64_image_is_omitted() {
        let messages = vec![image_message_with("image/png", "@@not base64@@".into())];
        let out = clamp_outbound_images(&messages).expect("must be rewritten");
        assert!(matches!(
            &out[0].content[0],
            ContentBlock::Text { text, .. } if text.starts_with("[Image omitted: image/png")
        ));
    }

    /// A request that is legal per image but too large in aggregate must be
    /// shrunk: several page-sized crops in one prompt is the shape the upstream
    /// answers with a silently truncated stream.
    #[test]
    fn aggregate_image_budget_shrinks_oversized_request() {
        // Two noise images whose per-image payload stays under the 10 MB cap but
        // whose sum is beyond the request budget.
        let a = encode_noise_png(900, 900);
        let b = encode_noise_png(900, 900);
        assert!(a.len() < IMAGE_BASE64_BYTE_LIMIT && b.len() < IMAGE_BASE64_BYTE_LIMIT);
        assert!(a.len() + b.len() > DEFAULT_REQUEST_IMAGE_BUDGET.target);

        let messages = vec![image_message(a.clone()), image_message(b.clone())];
        let out = clamp_outbound_images(&messages).expect("must be rewritten");

        let total: usize = out
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::Image { data, .. } => Some(data.len()),
                _ => None,
            })
            .sum();
        assert!(
            total <= DEFAULT_REQUEST_IMAGE_BUDGET.target,
            "aggregate payload {total} still exceeds the budget"
        );
        // Only the images needed to get under the budget are rewritten; the
        // others keep their original bytes, so at least one must have moved to
        // JPEG and every image must still carry readable dimensions.
        let mut rewritten = 0;
        for message in &out {
            let ContentBlock::Image { media_type, data } = &message.content[0] else {
                panic!("expected an image block");
            };
            if media_type == "image/jpeg" {
                rewritten += 1;
            }
            let (w, h) = dims(data);
            assert!(w > 100 && h > 100, "image collapsed to {w}x{h}");
        }
        assert!(rewritten >= 1, "no image was re-encoded to fit the budget");
    }

    #[test]
    fn aggregate_image_budget_keeps_dimensions_when_jpeg_fits() {
        // The real failure: two 3306x1170 page crops whose PNG payloads are
        // 5.0 MB and 6.4 MB of base64. Both are legal per image, so only the
        // aggregate budget can catch them, and the proportional share is what
        // keeps the text readable: the JPEG re-encode fits without downscaling.
        let a = encode_noise_png(1200, 600);
        let b = encode_noise_png(1200, 600);
        assert!(a.len() + b.len() > DEFAULT_REQUEST_IMAGE_BUDGET.target);

        let messages = vec![image_message(a), image_message(b)];
        let out = clamp_outbound_images(&messages).expect("must be rewritten");

        let mut total = 0usize;
        let mut reencoded = 0;
        for message in &out {
            let ContentBlock::Image { media_type, data } = &message.content[0] else {
                panic!("expected an image block");
            };
            if media_type == "image/jpeg" {
                reencoded += 1;
            }
            let (w, h) = dims(data);
            assert_eq!(
                (w, h),
                (1200, 600),
                "page crop was downscaled to {w}x{h}, which is unreadable for OCR"
            );
            total += data.len();
        }
        assert!(reencoded >= 1, "nothing was re-encoded to fit the budget");
        assert!(
            total <= DEFAULT_REQUEST_IMAGE_BUDGET.target,
            "aggregate payload {total} still exceeds the budget"
        );
    }

    /// A request already inside the budget keeps its bytes untouched.
    #[test]
    fn aggregate_image_budget_leaves_small_requests_alone() {
        let data = encode_png(64, 64);
        let messages = vec![image_message(data)];
        assert!(clamp_outbound_images(&messages).is_none());
    }

    /// Many images in one request must still land on the target in a single
    /// sweep. A one-image-per-pass algorithm needed more passes than any fixed
    /// bound once the floor bound the share, so a 20-image session stayed over
    /// budget and still went out oversized.
    #[test]
    fn aggregate_image_budget_converges_with_many_images() {
        let mut messages = Vec::new();
        for _ in 0..20 {
            messages.push(image_message(encode_noise_png(300, 300)));
        }
        let before: usize = messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::Image { data, .. } => Some(data.len()),
                _ => None,
            })
            .sum();
        assert!(
            before > DEFAULT_REQUEST_IMAGE_BUDGET.target,
            "test fixture must exceed the budget, got {before}"
        );

        let out = clamp_outbound_images(&messages).expect("must be rewritten");
        let after: usize = out
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::Image { data, .. } => Some(data.len()),
                _ => None,
            })
            .sum();
        assert!(
            after <= DEFAULT_REQUEST_IMAGE_BUDGET.target,
            "aggregate payload {after} still exceeds the target"
        );
        // Every image survives: shrinking was enough, so nothing was dropped.
        let images = out
            .iter()
            .flat_map(|m| m.content.iter())
            .filter(|b| matches!(b, ContentBlock::Image { .. }))
            .count();
        assert_eq!(images, 20, "no image should be dropped when shrinking fits");
    }

    /// When the per-image floor makes the target unreachable, the oldest images
    /// are dropped with a marker instead of the request going out oversized and
    /// being silently truncated. The budgets here are small on purpose: the
    /// mechanic is what is under test, not the production constants.
    #[test]
    fn aggregate_image_budget_drops_oldest_when_floor_binds() {
        let budget = RequestImageBudget {
            target: 200 * 1024,
            hard: 300 * 1024,
        };
        let mut messages = Vec::new();
        for _ in 0..10 {
            messages.push(image_message(encode_noise_png(300, 300)));
        }

        let out = clamp_outbound_images_with_budget(&messages, budget).expect("must be rewritten");

        let mut kept = 0usize;
        let mut markers = 0usize;
        let mut total = 0usize;
        for message in &out {
            for block in &message.content {
                match block {
                    ContentBlock::Image { data, .. } => {
                        kept += 1;
                        total += data.len();
                    }
                    ContentBlock::Text { text, .. } => {
                        assert!(
                            text.starts_with("[Image omitted:"),
                            "unexpected text block {text:?}"
                        );
                        markers += 1;
                    }
                    other => panic!("unexpected block {other:?}"),
                }
            }
        }
        assert!(markers > 0, "the oldest images should have been dropped");
        assert_eq!(kept + markers, 10, "no block may vanish without a marker");
        assert!(
            total <= budget.target,
            "aggregate payload {total} still exceeds the target"
        );
        // The most recent image is the one the model most needs: it must survive.
        assert!(
            matches!(out.last().unwrap().content[0], ContentBlock::Image { .. }),
            "the newest image was dropped, which inverts the priority"
        );
        // Oldest first: the first message must be the one that lost its image.
        assert!(
            matches!(out[0].content[0], ContentBlock::Text { .. }),
            "the oldest image should be dropped before newer ones"
        );
    }

    /// Providers with documented generous limits must not have their
    /// screenshots re-encoded for headroom they do not need.
    #[test]
    fn permissive_budget_leaves_large_but_legal_requests_alone() {
        let a = encode_noise_png(1000, 1000);
        let b = encode_noise_png(1000, 1000);
        let total = a.len() + b.len();
        assert!(
            total > DEFAULT_REQUEST_IMAGE_BUDGET.target
                && total < PERMISSIVE_REQUEST_IMAGE_BUDGET.target,
            "fixture must sit between the two budgets, got {total}"
        );
        let messages = vec![image_message(a), image_message(b)];

        assert!(
            clamp_outbound_images_with_budget(&messages, PERMISSIVE_REQUEST_IMAGE_BUDGET).is_none(),
            "a request inside the Anthropic limits must go out unchanged"
        );
        assert!(
            clamp_outbound_images(&messages).is_some(),
            "the same request must be clamped on an unknown-limit proxy route"
        );
    }

    /// The real incident: two 3306x1170 PNG page crops (11.4 MB of base64
    /// between them) that made the upstream close the stream with no error.
    /// Ignored by default because it reads files from the maintainer's scratch
    /// directory; run with `--ignored` where those crops exist.
    #[test]
    #[ignore = "reads the maintainer's scratch fixtures"]
    fn real_crop_pair_fits_default_budget() {
        let paths = [
            "/home/sk/.jcode/scratch/hdr-crop-19.png",
            "/home/sk/.jcode/scratch/hdr-crop-20.png",
        ];
        let mut messages = Vec::new();
        for path in paths {
            let Ok(bytes) = std::fs::read(path) else {
                eprintln!("skipping: {path} is absent");
                return;
            };
            messages.push(image_message(
                base64::engine::general_purpose::STANDARD.encode(bytes),
            ));
        }
        let before: usize = messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::Image { data, .. } => Some(data.len()),
                _ => None,
            })
            .sum();
        assert!(
            before > 10 * 1024 * 1024,
            "fixture must reproduce 11 MB, got {before}"
        );

        let out = clamp_outbound_images(&messages).expect("must be rewritten");
        let mut after = 0usize;
        for message in &out {
            let ContentBlock::Image { data, .. } = &message.content[0] else {
                panic!("the crops must stay images");
            };
            after += data.len();
            assert_eq!(
                dims(data),
                (3306, 1170),
                "a page crop was downscaled, which costs OCR legibility"
            );
        }
        eprintln!("real crops: {before} -> {after} base64 bytes");
        assert!(
            after <= DEFAULT_REQUEST_IMAGE_BUDGET.target,
            "real crops still total {after} bytes"
        );
    }
}
