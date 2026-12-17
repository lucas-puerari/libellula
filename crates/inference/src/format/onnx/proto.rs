//! A bounded protobuf reader for the parts of an ONNX model Libellula reads:
//! the graph's nodes and its initializers, whose data stays in the file.

use crate::Result;
use libellula_core::Factor;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};

// Real decoders have a few thousand nodes and initializers.
pub(super) const MAX_ITEMS: usize = 1 << 18;

pub(super) const MAX_NODE: u64 = 1 << 20;

pub(super) const MAX_NAME: u64 = 4 << 10;

pub(super) fn invalid(what: &str) -> crate::Error {
    crate::Error::Model(format!("invalid ONNX model: {what}"))
}

/// A seekable byte stream. One trait object keeps the parser monomorphic.
pub(super) trait Stream: Read + Seek {}

impl<T: Read + Seek> Stream for T {}

/// Protobuf fields of a message that lies in `[pos, end)` of a stream.
pub(super) struct Fields<'a> {
    reader: &'a mut dyn Stream,
    pos: u64,
    end: u64,
}

pub(super) enum Field {
    Varint(u64),
    Fixed32([u8; 4]),
    /// Offset and length of a length-delimited payload, not yet read.
    Bytes(u64, u64),
}

impl Fields<'_> {
    fn byte(&mut self) -> Result<u8> {
        let mut byte = [0];
        self.reader.read_exact(&mut byte)?;
        self.pos += 1;
        Ok(byte[0])
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(value);
            }
        }
        Err(invalid("varint"))
    }

    /// The next field number and value, or None at the end.
    fn next(&mut self) -> Result<Option<(u64, Field)>> {
        if self.pos >= self.end {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                self.skip(8)?;
                Field::Varint(0)
            }
            2 => {
                let len = self.varint()?;
                Field::Bytes(self.pos, len)
            }
            5 => {
                let mut bytes = [0; 4];
                self.reader.read_exact(&mut bytes)?;
                self.pos += 4;
                Field::Fixed32(bytes)
            }
            _ => return Err(invalid("wire type")),
        };
        if self.pos > self.end {
            return Err(invalid("truncated message"));
        }
        Ok(Some((key >> 3, value)))
    }

    fn skip(&mut self, len: u64) -> Result<()> {
        let len = i64::try_from(len).map_err(|_| invalid("length"))?;
        self.reader.seek_relative(len)?;
        self.pos += len as u64;
        Ok(())
    }

    /// Read a length-delimited payload of at most `limit` bytes.
    fn read(&mut self, len: u64, limit: u64) -> Result<Vec<u8>> {
        if len > limit || self.pos + len > self.end {
            return Err(invalid("field length"));
        }
        let mut bytes = vec![0; len as usize];
        self.reader.read_exact(&mut bytes)?;
        self.pos += len;
        Ok(bytes)
    }

    /// The fields of an embedded message of `len` bytes.
    fn message(&mut self, len: u64) -> Result<Fields<'_>> {
        // `len` comes from the file: an overflowing sum is truncated too.
        let end = self
            .pos
            .checked_add(len)
            .filter(|&end| end <= self.end)
            .ok_or_else(|| invalid("truncated message"))?;
        Ok(Fields {
            end,
            pos: self.pos,
            reader: self.reader,
        })
    }
}

/// An initializer stored inline as raw little-endian bytes.
#[derive(Debug)]
pub(super) struct Initializer {
    pub(super) dtype: u64,
    pub(super) dims: Vec<u64>,
    /// Offset in the model file, or in `location` until `open` resolves
    /// it to a source offset.
    pub(super) offset: u64,
    pub(super) bytes: u64,
    /// The external data file, if the data is not inline.
    pub(super) location: Option<String>,
}

#[derive(Debug, Default)]
pub(super) struct Node {
    pub(super) name: String,
    pub(super) op: String,
    pub(super) inputs: Vec<String>,
    pub(super) outputs: Vec<String>,
    pub(super) ints: HashMap<String, i64>,
    pub(super) floats: HashMap<String, f32>,
    pub(super) strings: HashMap<String, String>,
}

pub(super) fn string(bytes: Vec<u8>) -> Result<String> {
    String::from_utf8(bytes).map_err(|_| invalid("string"))
}

pub(super) fn node(bytes: &[u8]) -> Result<Node> {
    let mut cursor = std::io::Cursor::new(bytes);
    let end = bytes.len() as u64;
    let mut fields = Fields {
        reader: &mut cursor,
        pos: 0,
        end,
    };
    let mut node = Node::default();
    while let Some((number, value)) = fields.next()? {
        match (number, value) {
            (1, Field::Bytes(_, len)) => node.inputs.push(string(fields.read(len, MAX_NAME)?)?),
            (2, Field::Bytes(_, len)) => node.outputs.push(string(fields.read(len, MAX_NAME)?)?),
            (3, Field::Bytes(_, len)) => node.name = string(fields.read(len, MAX_NAME)?)?,
            (4, Field::Bytes(_, len)) => node.op = string(fields.read(len, MAX_NAME)?)?,
            (5, Field::Bytes(_, len)) => {
                let mut attribute = fields.message(len)?;
                let (mut name, mut int, mut float, mut text) = (String::new(), None, None, None);
                while let Some((number, value)) = attribute.next()? {
                    match (number, value) {
                        (1, Field::Bytes(_, len)) => name = string(attribute.read(len, MAX_NAME)?)?,
                        (3, Field::Varint(v)) => int = Some(v as i64),
                        (2, Field::Fixed32(f)) => float = Some(f32::from_le_bytes(f)),
                        (4, Field::Bytes(_, len)) => {
                            text = Some(string(attribute.read(len, MAX_NAME)?)?)
                        }
                        (_, Field::Bytes(_, len)) => attribute.skip(len)?,
                        _ => {}
                    }
                }
                let pos = attribute.pos;
                fields.pos = pos;
                if let Some(int) = int {
                    node.ints.insert(name.clone(), int);
                }
                if let Some(float) = float {
                    node.floats.insert(name.clone(), float);
                }
                if let Some(text) = text {
                    node.strings.insert(name, text);
                }
            }
            (_, Field::Bytes(_, len)) => fields.skip(len)?,
            _ => {}
        }
    }
    Ok(node)
}

pub(super) fn initializer(fields: &mut Fields<'_>, len: u64) -> Result<(String, Initializer)> {
    let mut tensor = fields.message(len)?;
    let (mut name, mut dtype, mut dims, mut raw) = (String::new(), 0, Vec::new(), None);
    let (mut external, mut entries) = (false, HashMap::new());
    while let Some((number, value)) = tensor.next()? {
        match (number, value) {
            (1, Field::Varint(d)) => dims.push(d),
            (1, Field::Bytes(_, len)) => {
                let mut packed = tensor.message(len)?;
                while packed.pos < packed.end {
                    dims.push(packed.varint()?);
                }
                let pos = packed.pos;
                tensor.pos = pos;
            }
            (2, Field::Varint(t)) => dtype = t,
            (8, Field::Bytes(_, len)) => name = string(tensor.read(len, MAX_NAME)?)?,
            (9, Field::Bytes(offset, len)) => {
                raw = Some((offset, len));
                tensor.skip(len)?;
            }
            (13, Field::Bytes(_, len)) => {
                // StringStringEntryProto: key 1, value 2.
                let mut entry = tensor.message(len)?;
                let (mut key, mut value) = (String::new(), String::new());
                while let Some((number, field)) = entry.next()? {
                    match (number, field) {
                        (1, Field::Bytes(_, len)) => key = string(entry.read(len, MAX_NAME)?)?,
                        (2, Field::Bytes(_, len)) => value = string(entry.read(len, MAX_NAME)?)?,
                        (_, Field::Bytes(_, len)) => entry.skip(len)?,
                        _ => {}
                    }
                }
                let pos = entry.pos;
                tensor.pos = pos;
                entries.insert(key, value);
            }
            (14, Field::Varint(location)) => external = location == 1,
            (_, Field::Bytes(_, len)) => tensor.skip(len)?,
            _ => {}
        }
        if dims.len() > 8 {
            return Err(invalid("too many dimensions"));
        }
    }
    let pos = tensor.pos;
    fields.pos = pos;
    let (mut offset, mut bytes) = raw.unwrap_or_default();
    let mut location = None;
    if external {
        // The offset defaults to zero; the length is required here.
        let start = entries.get("offset").map_or(Some(0), |v| v.parse().ok());
        let length = entries.get("length").and_then(|v| v.parse().ok());
        let (Some(file), Some(start), Some(length)) = (entries.remove("location"), start, length)
        else {
            return Err(invalid("external data"));
        };
        (offset, bytes, location) = (start, length, Some(file));
    }
    Ok((
        name,
        Initializer {
            dtype,
            dims,
            offset,
            bytes,
            location,
        },
    ))
}

/// Nodes and inline initializers of the graph in a model file.
pub(super) fn graph(file: &File) -> Result<(Vec<Node>, HashMap<String, Initializer>)> {
    let end = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut model = Fields {
        reader: &mut reader,
        pos: 0,
        end,
    };
    let (mut nodes, mut initializers) = (Vec::new(), HashMap::new());
    while let Some((number, value)) = model.next()? {
        let Field::Bytes(_, len) = value else {
            continue;
        };
        if number != 7 {
            model.skip(len)?;
            continue;
        }
        let mut graph = model.message(len)?;
        while let Some((number, value)) = graph.next()? {
            let Field::Bytes(_, len) = value else {
                continue;
            };
            match number {
                1 => nodes.push(node(&graph.read(len, MAX_NODE)?)?),
                5 => {
                    let (name, init) = initializer(&mut graph, len)?;
                    initializers.insert(name, init);
                }
                _ => graph.skip(len)?,
            }
            if nodes.len() > MAX_ITEMS || initializers.len() > MAX_ITEMS {
                return Err(invalid("too many nodes or initializers"));
            }
        }
        let pos = graph.pos;
        model.pos = pos;
    }
    Ok((nodes, initializers))
}

// TensorProto data types.
pub(super) const FLOAT: u64 = 1;

pub(super) const UINT8: u64 = 2;

pub(super) const FLOAT16: u64 = 10;

pub(super) const BFLOAT16: u64 = 16;

/// The kind of float data, or None.
pub(super) fn float_type(dtype: u64) -> Option<Factor> {
    match dtype {
        FLOAT => Some(Factor::F32),
        FLOAT16 => Some(Factor::F16),
        BFLOAT16 => Some(Factor::Bf16),
        _ => None,
    }
}
