//! End-to-end bridge IPC tests: both in-process `wire::pair()` + `server::serve_session`
//! and real subprocess IPC via `Client::spawn_local` against `examples/echo_loader`.

#![cfg(target_os = "linux")]

use std::path::PathBuf;

use async_data_loader::bridge::client::{Client, Error};
use async_data_loader::bridge::proto::{DType, FileRef, ParamKind, ParamSpec, Value};
use async_data_loader::bridge::{SessionConfig, server, wire};
use async_data_loader::loader::{
    ArraySpec, BatchMut, InputFile, Item, Loader, METADATA, Params, RESUME_STATE, Source,
};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adl-bridge-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("data")).unwrap();
    std::fs::write(d.join("data/hello.txt"), b"hello, world").unwrap();
    d
}

fn echo_loader_bin() -> PathBuf {
    // Integration test binaries live in `target/<profile>/deps/<name>-<hash>`;
    // examples built by `cargo test` live in `target/<profile>/examples/echo_loader`.
    let exe = std::env::current_exe().unwrap();
    let profile_dir = exe.parent().unwrap().parent().unwrap();
    profile_dir.join("examples").join("echo_loader")
}

struct InprocMetaLoader;

impl Loader for InprocMetaLoader {
    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec {
                name: "schema".into(),
                kind: ParamKind::Str { max_len: 256 },
                default: Some(Value::Str("{}".into())),
            },
            ParamSpec {
                name: "token".into(),
                kind: ParamKind::Bytes { max_len: 128 },
                default: Some(Value::Bytes(vec![])),
            },
        ]
    }
    fn files(&self) -> (u16, u16) {
        (0, 0)
    }
    fn open(
        &self,
        params: &Params,
        _files: Vec<InputFile>,
        resume: Option<&[u8]>,
    ) -> Result<Box<dyn Source>, String> {
        let next = match resume {
            None => 0u64,
            Some(b) => u64::from_le_bytes(b.try_into().map_err(|_| "bad resume")?),
        };
        Ok(Box::new(InprocMetaSource {
            schema: params.str("schema").to_owned(),
            token: params.bytes("token").to_vec(),
            next,
        }))
    }
}

struct InprocMetaSource {
    schema: String,
    token: Vec<u8>,
    next: u64,
}

struct InprocMetaItem {
    idx: u64,
    meta: Vec<u8>,
}

impl Source for InprocMetaSource {
    fn metadata(&self) -> Option<Vec<u8>> {
        let mut out = self.schema.as_bytes().to_vec();
        out.push(b'|');
        out.extend_from_slice(&self.token);
        Some(out)
    }
    fn max_layout(&self) -> Vec<ArraySpec> {
        vec![ArraySpec::new("w", DType::BF16, &[4])]
    }
    fn next(&mut self, _: &Params) -> Result<Box<dyn Item>, String> {
        let idx = self.next;
        self.next += 1;
        Ok(Box::new(InprocMetaItem {
            idx,
            meta: format!("seq={idx}").into_bytes(),
        }))
    }
    fn state(&self) -> Option<Vec<u8>> {
        Some(self.next.to_le_bytes().to_vec())
    }
    fn max_metadata_len(&self) -> usize {
        64
    }
}

impl Item for InprocMetaItem {
    fn layout(&self) -> Vec<ArraySpec> {
        vec![ArraySpec::new("w", DType::BF16, &[4])]
    }
    fn metadata(&self) -> Option<Vec<u8>> {
        Some(self.meta.clone())
    }
    fn fill(self: Box<Self>, batch: &mut BatchMut<'_>) -> Result<(), String> {
        let w = batch.array_mut::<u16>(0).unwrap();
        w.copy_from_slice(&[0x3f80, self.idx as u16, 0x4000, 0xbf80]);
        Ok(())
    }
}

#[test]
fn inprocess_socketpair_bridge_roundtrips_metadata_and_bf16() {
    let (client_fd, server_fd) = wire::pair().unwrap();
    let config = SessionConfig {
        request: 0,
        loader: "meta".into(),
        max_shared_bytes: 16 << 20,
        max_workers: 4,
        roots: vec![],
    };
    let srv = std::thread::spawn(move || server::serve_session(InprocMetaLoader, config, server_fd));

    let client = Client::from_connected(client_fd).unwrap();
    assert_eq!(client.info().loader, "meta");
    let (reg, _req_params) = client
        .register(
            2,
            vec![
                ("schema".into(), Value::Str("{\"k\":1}".into())),
                ("token".into(), Value::Bytes(vec![0, 1, 254, 255])),
            ],
            vec![],
            None,
            false,
        )
        .unwrap();
    assert_eq!(
        client.source_metadata(reg).unwrap(),
        b"{\"k\":1}|\x00\x01\xfe\xff"
    );

    client.start(2).unwrap();
    for i in 0..6u64 {
        let batch = client.get(reg).unwrap();
        assert_eq!(batch.metadata().unwrap().bytes(), format!("seq={i}").as_bytes());
        assert_eq!(
            batch.resume_state().unwrap().bytes(),
            (i + 1).to_le_bytes()
        );
        let w = batch.array("w").unwrap();
        assert_eq!(w.dtype, DType::BF16);
        let words: Vec<u16> = w
            .bytes()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(words, vec![0x3f80, i as u16, 0x4000, 0xbf80]);
    }
    client.close().unwrap();
    srv.join().unwrap().unwrap();
}

#[test]
fn subprocess_ipc_roundtrips_params_metadata_resume_bf16_and_64_arrays() {
    let bin = echo_loader_bin();
    assert!(
        bin.is_file(),
        "expected example binary at {} (run `cargo test` or `cargo build --example echo_loader`)",
        bin.display()
    );
    let d = scratch("subproc");
    let data = d.join("data");

    let client = Client::spawn_local(
        &bin,
        "echo",
        &[("corpus".into(), data.clone())],
        32 << 20,
        4,
    )
    .unwrap();
    assert_eq!(client.info().loader, "echo");
    assert_eq!(client.info().roots, vec!["corpus"]);

    // Kept-ready registration with Str/Bytes params, BF16, and 64 total arrays
    // (2 base + 1 bf16 + 59 extra + resume_state + metadata = 64).
    let (reg_full, _) = client
        .register(
            2,
            vec![
                ("n".into(), Value::Int(5)),
                ("tag".into(), Value::Str("subproc-v1".into())),
                ("blob".into(), Value::Bytes(vec![0xde, 0xad, 0x00, 0xbe, 0xef])),
                ("emit_bf16".into(), Value::Bool(true)),
                ("extra_arrays".into(), Value::Int(59)),
            ],
            vec![FileRef {
                root: "corpus".into(),
                path: "hello.txt".into(),
            }],
            None,
            false,
        )
        .unwrap();
    assert_eq!(
        client.source_metadata(reg_full).unwrap(),
        b"tag=subproc-v1;n=5;blob=\xde\xad\x00\xbe\xef"
    );

    // On-request registration with None source metadata and resume state.
    let (reg_req, req_specs) = client
        .register(
            2,
            vec![
                ("n".into(), Value::Int(12)),
                ("tag".into(), Value::Str("__no_source_meta__".into())),
            ],
            vec![FileRef {
                root: "corpus".into(),
                path: "hello.txt".into(),
            }],
            Some(10u64.to_le_bytes().to_vec()),
            true,
        )
        .unwrap();
    assert!(client.source_metadata(reg_req).is_none());
    assert_eq!(req_specs.len(), 2);

    client.start(2).unwrap();

    for i in 0..4u64 {
        let b = client.get(reg_full).unwrap();
        assert_eq!(b.arrays().len(), 64);
        assert_eq!(b.array("bytes").unwrap().bytes(), b"hello");
        assert_eq!(b.array(RESUME_STATE).unwrap().bytes(), (i + 1).to_le_bytes());
        assert_eq!(
            b.array(METADATA).unwrap().bytes(),
            format!("item={i};tag=subproc-v1;note=").as_bytes()
        );
        let w = b.array("weights").unwrap();
        assert_eq!(w.dtype, DType::BF16);
        assert_eq!(
            w.bytes(),
            &[0x80, 0x3f, 0x00, 0x40, 0x80, 0xbf, 0x00, 0x00]
        );
        assert_eq!(
            b.array("extra_58").unwrap().bytes(),
            &[58, 0, i as u8, 0]
        );
    }

    // On-request with Str note + resumed count 10.
    client
        .request(
            reg_req,
            vec![
                ("take".into(), Value::Int(7)),
                ("note".into(), Value::Str("hello-ipc".into())),
            ],
        )
        .unwrap();
    client
        .request(
            reg_req,
            vec![
                ("take".into(), Value::Int(3)),
                ("note".into(), Value::Str("__none__".into())),
            ],
        )
        .unwrap();

    let b0 = client.get(reg_req).unwrap();
    assert_eq!(b0.array("bytes").unwrap().bytes(), b"hello, ");
    assert_eq!(b0.array("count").unwrap().bytes(), 10u64.to_le_bytes());
    assert_eq!(
        b0.metadata().unwrap().bytes(),
        b"item=10;tag=__no_source_meta__;note=hello-ipc"
    );

    let b1 = client.get(reg_req).unwrap();
    assert_eq!(b1.array("bytes").unwrap().bytes(), b"hel");
    assert_eq!(b1.array("count").unwrap().bytes(), 11u64.to_le_bytes());
    assert!(b1.metadata().is_none());

    // Failure case check in a separate session.
    client.close().unwrap();

    let client2 = Client::spawn_local(
        &bin,
        "echo",
        &[("corpus".into(), data.clone())],
        8 << 20,
        2,
    )
    .unwrap();
    let (reg_fail, _) = client2
        .register(
            1,
            vec![
                ("n".into(), Value::Int(4)),
                ("fail_at".into(), Value::Int(0)),
            ],
            vec![FileRef {
                root: "corpus".into(),
                path: "hello.txt".into(),
            }],
            None,
            false,
        )
        .unwrap();
    client2.start(1).unwrap();
    assert!(matches!(
        client2.get(reg_fail),
        Err(Error::ProducerFailed(m)) if m.contains("item 0 fails")
    ));
    client2.close().unwrap();

    std::fs::remove_dir_all(&d).unwrap();
}
