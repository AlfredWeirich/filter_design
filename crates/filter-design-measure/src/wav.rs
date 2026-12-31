//! Dependency-free RIFF/WAVE reader and writer (PCM 16/24/32 bit, IEEE float 32/64 bit,
//! `WAVE_FORMAT_EXTENSIBLE`).
//!
//! Audio is represented as [`WavData`] (per-channel `f64` samples normalised to `[-1, 1]`).
//!
//! ```
//! use filter_design_measure::wav::{WavData, WavSampleFormat, read_wav_bytes, write_wav_bytes};
//!
//! let data = WavData::new(48_000, vec![vec![0.0, 0.5, -0.5]])?;
//! let bytes = write_wav_bytes(&data, WavSampleFormat::Float64)?;
//! assert_eq!(read_wav_bytes(&bytes)?, data);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fs;
use std::path::Path;

use crate::error::{MeasureError, MeasureResult};

/// Sample encoding format used when writing WAV files.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavSampleFormat {
    /// 16-bit signed little-endian PCM.
    Pcm16,
    /// 24-bit signed little-endian PCM.
    Pcm24,
    /// 32-bit signed little-endian PCM.
    Pcm32,
    /// 32-bit IEEE-754 floating point (`WAVE_FORMAT_IEEE_FLOAT`).
    Float32,
    /// 64-bit IEEE-754 floating point (`WAVE_FORMAT_IEEE_FLOAT`).
    Float64,
}

impl WavSampleFormat {
    fn format_tag(self) -> u16 {
        match self {
            Self::Pcm16 | Self::Pcm24 | Self::Pcm32 => 1,
            Self::Float32 | Self::Float64 => 3,
        }
    }

    fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Pcm24 => 24,
            Self::Pcm32 | Self::Float32 => 32,
            Self::Float64 => 64,
        }
    }
}

/// Decoded multi-channel audio data (normalised to `[-1.0, 1.0]`).
#[derive(Debug, Clone, PartialEq)]
pub struct WavData {
    /// Sample rate in $\text{Hz}$.
    pub sample_rate_hz: u32,
    /// Separate channels (`channels[ch][sample]`), all of equal length.
    pub channels: Vec<Vec<f64>>,
}

impl WavData {
    /// Creates validated multi-channel audio data.
    ///
    /// # Arguments
    /// * `sample_rate_hz` – sample rate in Hz (must be `> 0`).
    /// * `channels` – per-channel samples; at least one channel, all of equal length.
    ///
    /// # Errors
    /// [`MeasureError::WavFormatError`] if the sample rate is zero, no channel is given
    /// or the channel lengths differ.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::WavData;
    ///
    /// let wav = WavData::new(44_100, vec![vec![0.0; 4], vec![0.5; 4]])?;
    /// assert_eq!(wav.num_channels(), 2);
    /// // Mismatched channel lengths are rejected.
    /// assert!(WavData::new(44_100, vec![vec![0.0; 4], vec![0.0; 3]]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(sample_rate_hz: u32, channels: Vec<Vec<f64>>) -> MeasureResult<Self> {
        if sample_rate_hz == 0 {
            return Err(MeasureError::WavFormatError(
                "Abtastrate muss > 0 Hz sein".to_owned(),
            ));
        }
        if channels.is_empty() {
            return Err(MeasureError::WavFormatError(
                "WAV benötigt mindestens einen Kanal".to_owned(),
            ));
        }
        let n = channels[0].len();
        for (idx, ch) in channels.iter().enumerate() {
            if ch.len() != n {
                return Err(MeasureError::WavFormatError(format!(
                    "Kanal {idx} hat Länge {}, erwartet {n}",
                    ch.len()
                )));
            }
        }
        Ok(Self {
            sample_rate_hz,
            channels,
        })
    }

    /// Number of frames (samples per channel).
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::WavData;
    ///
    /// let wav = WavData::new(8_000, vec![vec![0.0; 10]])?;
    /// assert_eq!(wav.num_frames(), 10);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn num_frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Number of channels.
    ///
    /// # Examples
    /// ```
    /// use filter_design_measure::WavData;
    ///
    /// let wav = WavData::new(8_000, vec![vec![0.0; 2]; 3])?;
    /// assert_eq!(wav.num_channels(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }
}

#[derive(Debug, Clone, Copy)]
enum DecodedFormat {
    Pcm16,
    Pcm24,
    Pcm32,
    Float32,
    Float64,
}

fn read_u16_le(bytes: &[u8], offset: usize) -> MeasureResult<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| MeasureError::WavFormatError("Unerwartetes Dateiende (u16)".to_owned()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> MeasureResult<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| MeasureError::WavFormatError("Unerwartetes Dateiende (u32)".to_owned()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Decodes a RIFF/WAVE byte buffer into normalised `f64` channels.
///
/// Supports PCM 16/24/32 bit, IEEE float 32/64 bit and `WAVE_FORMAT_EXTENSIBLE`;
/// unknown chunks are skipped.
///
/// # Arguments
/// * `bytes` – complete contents of a `.wav` file.
///
/// # Returns
/// The decoded [`WavData`].
///
/// # Errors
/// [`MeasureError::WavFormatError`] for a missing/invalid header, truncated data or an
/// unsupported sample format.
///
/// # Examples
/// ```
/// use filter_design_measure::{WavData, WavSampleFormat, read_wav_bytes, write_wav_bytes};
///
/// let src = WavData::new(48_000, vec![vec![0.25, -0.25, 0.0]])?;
/// let bytes = write_wav_bytes(&src, WavSampleFormat::Pcm16)?;
/// let back = read_wav_bytes(&bytes)?;
/// assert_eq!(back.sample_rate_hz, 48_000);
/// assert!((back.channels[0][0] - 0.25).abs() < 1e-3);
/// assert!(read_wav_bytes(b"not a wav file").is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_wav_bytes(bytes: &[u8]) -> MeasureResult<WavData> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(MeasureError::WavFormatError(
            "Kein gültiger RIFF/WAVE-Header".to_owned(),
        ));
    }

    let mut pos = 12usize;
    let mut fmt: Option<(DecodedFormat, u16, u32, u16)> = None; // (format, channels, sample_rate, block_align)
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let chunk_size = read_u32_le(bytes, pos + 4)? as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or_else(|| MeasureError::WavFormatError("Chunk-Längenüberlauf".to_owned()))?;
        let payload = bytes.get(payload_start..payload_end).ok_or_else(|| {
            MeasureError::WavFormatError("Abgeschnittener RIFF-Chunk".to_owned())
        })?;

        if id == b"fmt " {
            if payload.len() < 16 {
                return Err(MeasureError::WavFormatError(
                    "fmt-Chunk ist kürzer als 16 Bytes".to_owned(),
                ));
            }
            let raw_tag = read_u16_le(payload, 0)?;
            let num_channels = read_u16_le(payload, 2)?;
            let sample_rate_hz = read_u32_le(payload, 4)?;
            let block_align = read_u16_le(payload, 12)?;
            let bits_per_sample = read_u16_le(payload, 14)?;

            let effective_tag = if raw_tag == 0xFFFE {
                if payload.len() < 40 {
                    return Err(MeasureError::WavFormatError(
                        "WAVE_FORMAT_EXTENSIBLE fmt-Chunk ist zu kurz".to_owned(),
                    ));
                }
                let subformat_tag = read_u16_le(payload, 24)?;
                let guid_tail = &payload[26..40];
                const STANDARD_TAIL: [u8; 14] = [
                    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
                    0x71,
                ];
                if guid_tail != STANDARD_TAIL {
                    return Err(MeasureError::WavFormatError(
                        "Unbekannte SubFormat-GUID in WAVE_FORMAT_EXTENSIBLE".to_owned(),
                    ));
                }
                subformat_tag
            } else {
                raw_tag
            };

            let decoded_fmt = match (effective_tag, bits_per_sample) {
                (1, 16) => DecodedFormat::Pcm16,
                (1, 24) => DecodedFormat::Pcm24,
                (1, 32) => DecodedFormat::Pcm32,
                (3, 32) => DecodedFormat::Float32,
                (3, 64) => DecodedFormat::Float64,
                _ => {
                    return Err(MeasureError::WavFormatError(format!(
                        "Nicht unterstütztes WAV-Format (tag={effective_tag}, bits={bits_per_sample})"
                    )));
                }
            };
            if num_channels == 0 || sample_rate_hz == 0 {
                return Err(MeasureError::WavFormatError(
                    "Kanalanzahl und Abtastrate müssen > 0 sein".to_owned(),
                ));
            }
            let expected_bytes_per_sample = (bits_per_sample / 8) as usize;
            let expected_align = num_channels as usize * expected_bytes_per_sample;
            if block_align as usize != expected_align {
                return Err(MeasureError::WavFormatError(format!(
                    "Ungültiges block_align={block_align}, erwartet {expected_align}"
                )));
            }
            fmt = Some((decoded_fmt, num_channels, sample_rate_hz, block_align));
        } else if id == b"data" {
            data_slice = Some(payload);
        }

        let pad = chunk_size & 1;
        pos = payload_end
            .checked_add(pad)
            .ok_or_else(|| MeasureError::WavFormatError("Chunk-Offset-Überlauf".to_owned()))?;
    }

    let (decoded_fmt, num_channels, sample_rate_hz, block_align) = fmt
        .ok_or_else(|| MeasureError::WavFormatError("fmt-Chunk fehlt".to_owned()))?;
    let data = data_slice
        .ok_or_else(|| MeasureError::WavFormatError("data-Chunk fehlt".to_owned()))?;

    let align = block_align as usize;
    let bps = align / (num_channels as usize);
    let num_frames = data.len() / align;
    let mut channels = vec![Vec::with_capacity(num_frames); num_channels as usize];

    for frame_idx in 0..num_frames {
        let base = frame_idx * align;
        for (ch_idx, ch) in channels.iter_mut().enumerate() {
            let off = base + ch_idx * bps;
            let sample = match decoded_fmt {
                DecodedFormat::Pcm16 => {
                    let v = i16::from_le_bytes([data[off], data[off + 1]]);
                    (v as f64) / 32_768.0
                }
                DecodedFormat::Pcm24 => {
                    let raw = (data[off] as i32)
                        | ((data[off + 1] as i32) << 8)
                        | ((data[off + 2] as i32) << 16);
                    let signed = (raw << 8) >> 8;
                    (signed as f64) / 8_388_608.0
                }
                DecodedFormat::Pcm32 => {
                    let v = i32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    (v as f64) / 2_147_483_648.0
                }
                DecodedFormat::Float32 => {
                    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                        as f64
                }
                DecodedFormat::Float64 => f64::from_le_bytes([
                    data[off],
                    data[off + 1],
                    data[off + 2],
                    data[off + 3],
                    data[off + 4],
                    data[off + 5],
                    data[off + 6],
                    data[off + 7],
                ]),
            };
            ch.push(sample);
        }
    }

    Ok(WavData {
        sample_rate_hz,
        channels,
    })
}

/// Reads a WAV file from the file system.
///
/// # Arguments
/// * `path` – path of the `.wav` file.
///
/// # Errors
/// [`MeasureError::IoError`] if the file cannot be read, otherwise the errors of
/// [`read_wav_bytes`].
///
/// # Examples
/// ```
/// use filter_design_measure::{WavData, WavSampleFormat, read_wav_file, write_wav_file};
///
/// let path = std::env::temp_dir().join("fdm_doc_read_wav_file.wav");
/// let src = WavData::new(16_000, vec![vec![0.5, -0.5]])?;
/// write_wav_file(&path, &src, WavSampleFormat::Float32)?;
/// assert_eq!(read_wav_file(&path)?, src);
/// # std::fs::remove_file(&path).ok();
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_wav_file(path: impl AsRef<Path>) -> MeasureResult<WavData> {
    let bytes = fs::read(path).map_err(|e| MeasureError::IoError(e.to_string()))?;
    read_wav_bytes(&bytes)
}

/// Encodes multi-channel audio data into a RIFF/WAVE byte buffer.
///
/// Samples are clamped to `[-1, 1]` for integer formats.
///
/// # Arguments
/// * `data` – audio to encode.
/// * `format` – target sample encoding.
///
/// # Errors
/// [`MeasureError::WavFormatError`] if the data is invalid (zero sample rate, no
/// channels, unequal channel lengths).
///
/// # Examples
/// ```
/// use filter_design_measure::{WavData, WavSampleFormat, write_wav_bytes};
///
/// let wav = WavData::new(48_000, vec![vec![0.0; 100]])?;
/// let bytes = write_wav_bytes(&wav, WavSampleFormat::Pcm16)?;
/// assert_eq!(&bytes[0..4], b"RIFF");
/// assert_eq!(&bytes[8..12], b"WAVE");
/// assert_eq!(bytes.len(), 44 + 100 * 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_wav_bytes(data: &WavData, format: WavSampleFormat) -> MeasureResult<Vec<u8>> {
    if data.sample_rate_hz == 0 {
        return Err(MeasureError::WavFormatError(
            "Abtastrate muss > 0 Hz sein".to_owned(),
        ));
    }
    if data.channels.is_empty() {
        return Err(MeasureError::WavFormatError(
            "WAV benötigt mindestens einen Kanal".to_owned(),
        ));
    }
    let num_frames = data.channels[0].len();
    for (idx, ch) in data.channels.iter().enumerate() {
        if ch.len() != num_frames {
            return Err(MeasureError::WavFormatError(format!(
                "Kanal {idx} hat Länge {}, erwartet {num_frames}",
                ch.len()
            )));
        }
    }
    let num_channels = u16::try_from(data.channels.len()).map_err(|_| {
        MeasureError::WavFormatError("Zu viele Audiokanäle für WAV-Header".to_owned())
    })?;
    let bits = format.bits_per_sample();
    let bps = (bits / 8) as usize;
    let block_align = num_channels
        .checked_mul(bits / 8)
        .ok_or_else(|| MeasureError::WavFormatError("block_align-Überlauf".to_owned()))?;
    let byte_rate = data
        .sample_rate_hz
        .checked_mul(block_align as u32)
        .ok_or_else(|| MeasureError::WavFormatError("byte_rate-Überlauf".to_owned()))?;
    let data_len = num_frames
        .checked_mul(block_align as usize)
        .ok_or_else(|| MeasureError::WavFormatError("Datengröße zu groß für WAV".to_owned()))?;
    let data_len_u32 = u32::try_from(data_len)
        .map_err(|_| MeasureError::WavFormatError("WAV-Datei überschreitet 4 GiB".to_owned()))?;
    let pad = data_len & 1;
    let riff_size = 36u32
        .checked_add(data_len_u32)
        .and_then(|s| s.checked_add(pad as u32))
        .ok_or_else(|| MeasureError::WavFormatError("RIFF-Größenüberlauf".to_owned()))?;

    let mut out = Vec::with_capacity(44 + data_len + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format.format_tag().to_le_bytes());
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&data.sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());

    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len_u32.to_le_bytes());

    for frame_idx in 0..num_frames {
        for ch in &data.channels {
            let s = ch[frame_idx];
            if !s.is_finite() {
                return Err(MeasureError::WavFormatError(
                    "Audiodaten enthalten NaN oder Infinity".to_owned(),
                ));
            }
            match format {
                WavSampleFormat::Pcm16 => {
                    let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                    out.extend_from_slice(&q.to_le_bytes());
                }
                WavSampleFormat::Pcm24 => {
                    let q = (s.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
                    let b = q.to_le_bytes();
                    out.extend_from_slice(&b[0..3]);
                }
                WavSampleFormat::Pcm32 => {
                    let q = (s.clamp(-1.0, 1.0) * 2_147_483_647.0).round() as i32;
                    out.extend_from_slice(&q.to_le_bytes());
                }
                WavSampleFormat::Float32 => {
                    out.extend_from_slice(&(s as f32).to_le_bytes());
                }
                WavSampleFormat::Float64 => {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
    if pad == 1 {
        out.push(0);
    }
    debug_assert_eq!(out.len(), 44 + num_frames * data.channels.len() * bps + pad);
    Ok(out)
}

/// Writes multi-channel audio data to a WAV file.
///
/// # Arguments
/// * `path` – destination file path.
/// * `data` – audio to write.
/// * `format` – target sample encoding.
///
/// # Errors
/// Errors of [`write_wav_bytes`], or [`MeasureError::IoError`] if writing fails.
///
/// # Examples
/// ```
/// use filter_design_measure::{WavData, WavSampleFormat, write_wav_file};
///
/// let path = std::env::temp_dir().join("fdm_doc_write_wav_file.wav");
/// let wav = WavData::new(48_000, vec![vec![0.0; 10]])?;
/// write_wav_file(&path, &wav, WavSampleFormat::Pcm24)?;
/// assert_eq!(std::fs::metadata(&path)?.len(), 44 + 30);
/// # std::fs::remove_file(&path).ok();
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_wav_file(
    path: impl AsRef<Path>,
    data: &WavData,
    format: WavSampleFormat,
) -> MeasureResult<()> {
    let bytes = write_wav_bytes(data, format)?;
    fs::write(path, bytes).map_err(|e| MeasureError::IoError(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_all_formats_and_unknown_chunks() {
        let src = WavData::new(
            48_000,
            vec![
                vec![0.0, 0.25, -0.5, 0.75, -0.125],
                vec![-0.25, 0.5, 0.0, -0.75, 0.333],
            ],
        )
        .unwrap();

        for (fmt, tol) in [
            (WavSampleFormat::Pcm16, 1e-4),
            (WavSampleFormat::Pcm24, 1e-6),
            (WavSampleFormat::Pcm32, 1e-8),
            (WavSampleFormat::Float32, 1e-7),
            (WavSampleFormat::Float64, 1e-14),
        ] {
            let bytes = write_wav_bytes(&src, fmt).unwrap();
            let got = read_wav_bytes(&bytes).unwrap();
            assert_eq!(got.sample_rate_hz, 48_000);
            assert_eq!(got.num_channels(), 2);
            assert_eq!(got.num_frames(), 5);
            for ch in 0..2 {
                for i in 0..5 {
                    assert!(
                        (got.channels[ch][i] - src.channels[ch][i]).abs() < tol,
                        "fmt={fmt:?} ch={ch} i={i}: got={}, src={}",
                        got.channels[ch][i],
                        src.channels[ch][i]
                    );
                }
            }
        }

        // Unknown JUNK chunk with odd length (incl. padding byte) is cleanly skipped.
        let mut bytes = write_wav_bytes(&src, WavSampleFormat::Float32).unwrap();
        let mut with_junk = Vec::with_capacity(bytes.len() + 12);
        with_junk.extend_from_slice(&bytes[0..12]);
        with_junk.extend_from_slice(b"JUNK");
        with_junk.extend_from_slice(&3u32.to_le_bytes());
        with_junk.extend_from_slice(b"abc\0"); // 3 bytes + 1 padding byte
        with_junk.extend_from_slice(&bytes[12..]);
        let new_riff_len = (with_junk.len() - 8) as u32;
        with_junk[4..8].copy_from_slice(&new_riff_len.to_le_bytes());
        let parsed = read_wav_bytes(&with_junk).unwrap();
        assert_eq!(parsed.num_frames(), 5);

        // Error case: invalid header.
        bytes[0] = b'X';
        assert!(matches!(
            read_wav_bytes(&bytes),
            Err(MeasureError::WavFormatError(_))
        ));

        // File round-trip in temp directory.
        let path = std::env::temp_dir().join("filter_design_measure_wav_test.wav");
        write_wav_file(&path, &src, WavSampleFormat::Float32).unwrap();
        let loaded = read_wav_file(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.num_frames(), 5);
    }
}
