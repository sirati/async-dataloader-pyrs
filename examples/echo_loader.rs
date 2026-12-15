//! Standalone bridge loader binary used as an example and for subprocess IPC tests.
//!
//! Serves a `Loader` over `bridge::server::run` exercising typed parameters
//! (`Int`, `Bool`, `Str`, `Bytes`), `Source::metadata()`, `Item::metadata()`,
//! `RESUME_STATE`, `DType::BF16`, on-request parameters, and up to 64 arrays.

use std::io::Read;

use async_data_loader::loader::{
    ArraySpec, BatchMut, DType, InputFile, Item, Loader, ParamKind, ParamSpec, Params, Source,
    Value,
};

struct EchoLoader;

impl Loader for EchoLoader {
    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec {
                name: "n".into(),
                kind: ParamKind::Int { min: 1, max: 64 },
                default: None,
            },
            ParamSpec {
                name: "tag".into(),
                kind: ParamKind::Str { max_len: 256 },
                default: Some(Value::Str("default".into())),
            },
            ParamSpec {
                name: "blob".into(),
                kind: ParamKind::Bytes { max_len: 512 },
                default: Some(Value::Bytes(Vec::new())),
            },
            ParamSpec {
                name: "emit_bf16".into(),
                kind: ParamKind::Bool,
                default: Some(Value::Bool(false)),
            },
            ParamSpec {
                name: "extra_arrays".into(),
                kind: ParamKind::Int { min: 0, max: 60 },
                default: Some(Value::Int(0)),
            },
            ParamSpec {
                name: "fail_at".into(),
                kind: ParamKind::Int { min: -1, max: 1000 },
                default: Some(Value::Int(-1)),
            },
        ]
    }

    fn files(&self) -> (u16, u16) {
        (1, 1)
    }

    fn takes_dirs(&self) -> bool {
        true
    }

    fn open(
        &self,
        params: &Params,
        mut files: Vec<InputFile>,
        resume: Option<&[u8]>,
    ) -> Result<Box<dyn Source>, String> {
        let input = files.pop().unwrap();
        let n = params.int("n") as usize;
        let mut data = match &input.dir {
            Some(d) => {
                let mut names: Vec<_> = d
                    .entries()
                    .map_err(|e| e.to_string())?
                    .into_iter()
                    .map(|(name, _)| name)
                    .collect();
                names.sort();
                names.join(",").into_bytes()
            }
            None => {
                let mut v = Vec::new();
                (&input.file)
                    .read_to_end(&mut v)
                    .map_err(|e| e.to_string())?;
                v
            }
        };
        if data.len() < n {
            return Err(format!("{}: shorter than {n}", input.path));
        }
        data.truncate(n);
        let next = match resume {
            None => 0,
            Some(b) => u64::from_le_bytes(b.try_into().map_err(|_| "invalid EchoLoader state")?),
        };
        Ok(Box::new(EchoSource {
            data,
            tag: params.str("tag").to_owned(),
            blob: params.bytes("blob").to_vec(),
            emit_bf16: params.bool("emit_bf16"),
            extra_arrays: params.int("extra_arrays") as usize,
            next,
            fail_at: params.int("fail_at"),
        }))
    }
}

struct EchoSource {
    data: Vec<u8>,
    tag: String,
    blob: Vec<u8>,
    emit_bf16: bool,
    extra_arrays: usize,
    next: u64,
    fail_at: i64,
}

struct EchoItem {
    bytes: Vec<u8>,
    count: u64,
    emit_bf16: bool,
    extra_arrays: usize,
    meta: Option<Vec<u8>>,
}

impl Source for EchoSource {
    fn request_params(&self) -> Vec<ParamSpec> {
        let n = self.data.len() as i64;
        vec![
            ParamSpec {
                name: "take".into(),
                kind: ParamKind::Int { min: 1, max: n },
                default: Some(Value::Int(n)),
            },
            ParamSpec {
                name: "note".into(),
                kind: ParamKind::Str { max_len: 128 },
                default: Some(Value::Str(String::new())),
            },
        ]
    }

    fn metadata(&self) -> Option<Vec<u8>> {
        if self.tag == "__no_source_meta__" {
            return None;
        }
        let mut out = format!("tag={};n={};blob=", self.tag, self.data.len()).into_bytes();
        out.extend_from_slice(&self.blob);
        Some(out)
    }

    fn max_layout(&self) -> Vec<ArraySpec> {
        let mut specs = vec![
            ArraySpec::new("bytes", DType::U8, &[self.data.len() as u64]),
            ArraySpec::new("count", DType::U64, &[1]),
        ];
        if self.emit_bf16 {
            specs.push(ArraySpec::new("weights", DType::BF16, &[4]));
        }
        for i in 0..self.extra_arrays {
            specs.push(ArraySpec::new(&format!("extra_{i}"), DType::U16, &[2]));
        }
        specs
    }

    fn next(&mut self, request: &Params) -> Result<Box<dyn Item>, String> {
        let i = self.next;
        self.next += 1;
        if i as i64 == self.fail_at {
            return Err(format!("item {i} fails"));
        }
        let take = request.int("take") as usize;
        let note = request.str("note");
        let meta = if note == "__none__" {
            None
        } else if note == "__empty__" {
            Some(Vec::new())
        } else {
            Some(format!("item={i};tag={};note={note}", self.tag).into_bytes())
        };
        Ok(Box::new(EchoItem {
            bytes: self.data[..take].to_vec(),
            count: i,
            emit_bf16: self.emit_bf16,
            extra_arrays: self.extra_arrays,
            meta,
        }))
    }

    fn state(&self) -> Option<Vec<u8>> {
        Some(self.next.to_le_bytes().to_vec())
    }

    fn max_metadata_len(&self) -> usize {
        512
    }
}

impl Item for EchoItem {
    fn layout(&self) -> Vec<ArraySpec> {
        let mut specs = vec![
            ArraySpec::new("bytes", DType::U8, &[self.bytes.len() as u64]),
            ArraySpec::new("count", DType::U64, &[1]),
        ];
        if self.emit_bf16 {
            specs.push(ArraySpec::new("weights", DType::BF16, &[4]));
        }
        for i in 0..self.extra_arrays {
            specs.push(ArraySpec::new(&format!("extra_{i}"), DType::U16, &[2]));
        }
        specs
    }

    fn metadata(&self) -> Option<Vec<u8>> {
        self.meta.clone()
    }

    fn fill(self: Box<Self>, out: &mut BatchMut<'_>) -> Result<(), String> {
        out.bytes_mut(0).copy_from_slice(&self.bytes);
        out.array_mut::<u64>(1).unwrap()[0] = self.count;
        let mut idx = 2;
        if self.emit_bf16 {
            // BF16 bit patterns for 1.0, 2.0, -1.0, 0.0
            let w = out
                .array_mut::<u16>(idx)
                .ok_or("BF16 array must accept u16 slice")?;
            w.copy_from_slice(&[0x3f80, 0x4000, 0xbf80, 0x0000]);
            idx += 1;
        }
        for i in 0..self.extra_arrays {
            let s = out.array_mut::<u16>(idx + i).unwrap();
            s[0] = i as u16;
            s[1] = self.count as u16;
        }
        Ok(())
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    async_data_loader::bridge::server::run(EchoLoader);
    #[cfg(not(target_os = "linux"))]
    {
        eprintln!("echo_loader requires Linux");
        std::process::exit(1);
    }
}
