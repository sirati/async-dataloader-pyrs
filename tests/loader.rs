//! The loader interface run in-process: parameters (including Str and Bytes),
//! inputs beneath data roots, layouts, items in order, requests, resuming,
//! registration-level and per-item metadata, BF16, and up to 64 arrays.

use std::io::Read;

use async_data_loader::GetError;
use async_data_loader::loader::{
    ArraySpec, BatchMut, DType, InputFile, Item, Layout, Loader, LocalPool, METADATA, ParamKind,
    ParamSpec, Params, RESUME_STATE, Source, Stream, Value, fill_detached, next_detached,
};

struct Head;

fn int(name: &str, min: i64, max: i64, default: Option<i64>) -> ParamSpec {
    ParamSpec {
        name: name.into(),
        kind: ParamKind::Int { min, max },
        default: default.map(Value::Int),
    }
}

impl Loader for Head {
    fn params(&self) -> Vec<ParamSpec> {
        vec![
            int("n", 1, 64, None),
            int("fail_at", -1, 1000, Some(-1)),
            ParamSpec {
                name: "label".into(),
                kind: ParamKind::Str { max_len: 128 },
                default: Some(Value::Str("default".into())),
            },
            ParamSpec {
                name: "salt".into(),
                kind: ParamKind::Bytes { max_len: 64 },
                default: Some(Value::Bytes(Vec::new())),
            },
            ParamSpec {
                name: "extra_arrays".into(),
                kind: ParamKind::Int { min: 0, max: 59 },
                default: Some(Value::Int(0)),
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
                    .map(|(n, _)| n)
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
            Some(b) => u64::from_le_bytes(b.try_into().map_err(|_| "not a Head state")?),
        };
        Ok(Box::new(HeadSource {
            data,
            label: params.str("label").to_owned(),
            salt: params.bytes("salt").to_vec(),
            extra_arrays: params.int("extra_arrays") as usize,
            next,
            fail_at: params.int("fail_at"),
        }))
    }
}

struct HeadSource {
    data: Vec<u8>,
    label: String,
    salt: Vec<u8>,
    extra_arrays: usize,
    next: u64,
    fail_at: i64,
}

struct HeadItem {
    bytes: Vec<u8>,
    count: u64,
    extra_arrays: usize,
    item_meta: Option<Vec<u8>>,
}

impl Source for HeadSource {
    fn request_params(&self) -> Vec<ParamSpec> {
        let n = self.data.len() as i64;
        vec![
            int("take", 1, n, Some(n)),
            ParamSpec {
                name: "meta_note".into(),
                kind: ParamKind::Str { max_len: 64 },
                default: Some(Value::Str(String::new())),
            },
        ]
    }
    fn metadata(&self) -> Option<Vec<u8>> {
        let mut m = format!("label={};salt=", self.label).into_bytes();
        m.extend_from_slice(&self.salt);
        Some(m)
    }
    fn max_layout(&self) -> Vec<ArraySpec> {
        let mut specs = vec![
            ArraySpec::new("bytes", DType::U8, &[self.data.len() as u64]),
            ArraySpec::new("count", DType::U64, &[1]),
            ArraySpec::new("bf16_vals", DType::BF16, &[2]),
        ];
        for i in 0..self.extra_arrays {
            specs.push(ArraySpec::new(&format!("x_{i}"), DType::U16, &[1]));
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
        let note = request.str("meta_note");
        let item_meta = if note == "__none__" {
            None
        } else if note == "__empty__" {
            Some(Vec::new())
        } else {
            Some(format!("i={i};label={};note={note}", self.label).into_bytes())
        };
        Ok(Box::new(HeadItem {
            bytes: self.data[..take].to_vec(),
            count: i,
            extra_arrays: self.extra_arrays,
            item_meta,
        }))
    }
    fn state(&self) -> Option<Vec<u8>> {
        Some(self.next.to_le_bytes().to_vec())
    }
    fn max_metadata_len(&self) -> usize {
        256
    }
}

impl Item for HeadItem {
    fn layout(&self) -> Vec<ArraySpec> {
        let mut specs = vec![
            ArraySpec::new("bytes", DType::U8, &[self.bytes.len() as u64]),
            ArraySpec::new("count", DType::U64, &[1]),
            ArraySpec::new("bf16_vals", DType::BF16, &[2]),
        ];
        for i in 0..self.extra_arrays {
            specs.push(ArraySpec::new(&format!("x_{i}"), DType::U16, &[1]));
        }
        specs
    }
    fn metadata(&self) -> Option<Vec<u8>> {
        self.item_meta.clone()
    }
    fn fill(self: Box<Self>, out: &mut BatchMut<'_>) -> Result<(), String> {
        if self.count % 3 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        out.bytes_mut(0).copy_from_slice(&self.bytes);
        out.array_mut::<u64>(1).unwrap()[0] = self.count;
        let bf = out.array_mut::<u16>(2).unwrap();
        bf[0] = 0x3f80;
        bf[1] = 0x4000;
        for i in 0..self.extra_arrays {
            out.array_mut::<u16>(3 + i).unwrap()[0] = (self.count as u16).wrapping_add(i as u16);
        }
        Ok(())
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("adl-loader-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("data/sub")).unwrap();
    std::fs::write(d.join("data/hello.txt"), b"hello, world").unwrap();
    std::fs::write(d.join("secret"), b"outside").unwrap();
    std::os::unix::fs::symlink("../secret", d.join("data/escape")).unwrap();
    d
}

fn count(item: &async_data_loader::loader::OwnedBatch) -> u64 {
    u64::from_le_bytes(item.array("count").unwrap().1.try_into().unwrap())
}

#[test]
fn a_planning_panic_unparks_later_tickets() {
    struct Panics;
    impl Source for Panics {
        fn max_layout(&self) -> Vec<ArraySpec> {
            vec![ArraySpec::new("value", DType::U8, &[1])]
        }
        fn next(&mut self, _: &Params) -> Result<Box<dyn Item>, String> {
            panic!("broken loader")
        }
    }
    let stream = std::sync::Arc::new(Stream::new(Box::new(Panics), false).unwrap());
    let later = stream.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || tx.send(later.next(1).is_err()).unwrap());
    assert!(stream.next(0).is_err());
    assert!(rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap());
    waiter.join().unwrap();
}

#[test]
fn params_resolve_str_bytes_and_legacy_types() {
    let specs = Head.params();
    let p = Params::resolve(
        &specs,
        vec![
            ("n".into(), Value::Int(3)),
            ("label".into(), Value::Str("vocab-v1".into())),
            ("salt".into(), Value::Bytes(vec![0, 255, 17])),
        ],
    )
    .unwrap();
    assert_eq!((p.int("n"), p.int("fail_at")), (3, -1));
    assert_eq!(p.str("label"), "vocab-v1");
    assert_eq!(p.bytes("salt"), &[0, 255, 17]);

    for bad in [
        vec![],
        vec![("n".into(), Value::Int(0))],
        vec![("n".into(), Value::Bool(true))],
        vec![("m".into(), Value::Int(3))],
        vec![("n".into(), Value::Int(3)), ("n".into(), Value::Int(4))],
        vec![("n".into(), Value::Ints(vec![3]))],
        vec![
            ("n".into(), Value::Int(3)),
            ("label".into(), Value::Str("a\0b".into())),
        ],
        vec![
            ("n".into(), Value::Int(3)),
            ("label".into(), Value::Str("x".repeat(129))),
        ],
        vec![
            ("n".into(), Value::Int(3)),
            ("salt".into(), Value::Bytes(vec![0; 65])),
        ],
        vec![
            ("n".into(), Value::Int(3)),
            ("salt".into(), Value::Str("wrong".into())),
        ],
    ] {
        assert!(Params::resolve(&specs, bad).is_err());
    }

    let ints = [ParamSpec {
        name: "xs".into(),
        kind: ParamKind::Ints {
            min: 0,
            max: 9,
            max_len: 3,
        },
        default: Some(Value::Ints(vec![])),
    }];
    assert_eq!(
        Params::resolve(&ints, vec![]).unwrap().ints("xs"),
        &[] as &[i64]
    );
    let p = Params::resolve(&ints, vec![("xs".into(), Value::Ints(vec![1, 9]))]).unwrap();
    assert_eq!(p.ints("xs"), [1, 9]);
    assert!(Params::resolve(&ints, vec![("xs".into(), Value::Ints(vec![1, 2, 3, 4]))]).is_err());
    assert!(Params::resolve(&ints, vec![("xs".into(), Value::Ints(vec![10]))]).is_err());
}

#[test]
fn local_pool_serves_items_metadata_bf16_and_failures() {
    let d = scratch("pool");
    let data = d.join("data");
    let mut pool = LocalPool::new(Head, &[("corpus".into(), data.as_path())]).unwrap();
    let a = pool
        .register(
            2,
            vec![
                ("n".into(), Value::Int(5)),
                ("label".into(), Value::Str("train".into())),
                ("salt".into(), Value::Bytes(vec![1, 2, 3])),
            ],
            &[("corpus", "hello.txt")],
        )
        .unwrap();
    let b = pool
        .register(1, vec![("n".into(), Value::Int(9))], &[("corpus", "")])
        .unwrap();
    let c = pool
        .register(
            1,
            vec![
                ("n".into(), Value::Int(1)),
                ("fail_at".into(), Value::Int(0)),
            ],
            &[("corpus", "hello.txt")],
        )
        .unwrap();

    // Registration-level metadata available before start.
    assert_eq!(
        pool.source_metadata(a).unwrap(),
        b"label=train;salt=\x01\x02\x03"
    );
    assert!(pool.source_metadata(99).is_none());

    // Inputs stay beneath the root.
    for (root, path) in [
        ("corpus", "escape"),
        ("corpus", "../secret"),
        ("other", "x"),
    ] {
        assert!(
            pool.register(1, vec![("n".into(), Value::Int(1))], &[(root, path)])
                .is_err()
        );
    }
    assert!(
        pool.register(
            1,
            vec![("n".into(), Value::Int(64))],
            &[("corpus", "hello.txt")]
        )
        .is_err()
    );
    assert!(
        pool.register_with(
            1,
            vec![("n".into(), Value::Int(1))],
            &[("corpus", "hello.txt")],
            Some(b"x"),
            false
        )
        .is_err()
    );

    let (entries, more) = pool.list("corpus", "", 0).unwrap();
    assert!(!more);
    let names: Vec<_> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["escape", "hello.txt", "sub"]);
    assert_eq!(
        pool.request_params(a).unwrap()[0].kind,
        ParamKind::Int { min: 1, max: 5 }
    );

    pool.start(3).unwrap();
    for i in 0..30 {
        let item = pool.get(a).unwrap();
        assert_eq!(item.array("bytes").unwrap().1, b"hello");
        assert_eq!(count(&item), i);
        assert_eq!(item.array(RESUME_STATE).unwrap().1, (i + 1).to_le_bytes());
        assert_eq!(item.resume_state().unwrap(), (i + 1).to_le_bytes());
        let expected_meta = format!("i={i};label=train;note=");
        assert_eq!(item.metadata().unwrap(), expected_meta.as_bytes());
        assert_eq!(item.array(METADATA).unwrap().1, expected_meta.as_bytes());
        let (bf_desc, bf_bytes) = item.array("bf16_vals").unwrap();
        assert_eq!(bf_desc.dtype, DType::BF16);
        assert_eq!(bf_bytes, &[0x80, 0x3f, 0x00, 0x40]);
    }
    assert!(
        pool.request(a, vec![]).is_err(),
        "a registration kept ready takes no requests"
    );
    assert_eq!(pool.get(b).unwrap().array("bytes").unwrap().1, b"escape,he");
    assert!(matches!(pool.get(c), Err(GetError::Failed(m)) if m.contains("item 0 fails")));
    pool.close();
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn requests_shape_items_metadata_and_resume_goes_on() {
    let d = scratch("requests");
    let data = d.join("data");
    let mut pool = LocalPool::new(Head, &[("corpus".into(), data.as_path())]).unwrap();
    let files = [("corpus", "hello.txt")];
    let n = || {
        vec![
            ("n".into(), Value::Int(12)),
            ("label".into(), Value::Str("req".into())),
        ]
    };
    let r = pool.register_with(2, n(), &files, None, true).unwrap();
    let s = pool
        .register_with(1, n(), &files, Some(&7u64.to_le_bytes()), true)
        .unwrap();
    pool.start(4).unwrap();
    let takes = [
        (3i64, "first"),
        (12, "__empty__"),
        (1, "__none__"),
        (7, "fourth"),
    ];
    for &(t, note) in &takes {
        pool.request(
            r,
            vec![
                ("take".into(), Value::Int(t)),
                ("meta_note".into(), Value::Str(note.into())),
            ],
        )
        .unwrap();
    }
    assert!(
        pool.request(r, vec![("take".into(), Value::Int(13))])
            .is_err()
    );
    assert!(
        pool.request(r, vec![("other".into(), Value::Int(1))])
            .is_err()
    );

    let mut state = Vec::new();
    for (i, &(t, note)) in takes.iter().enumerate() {
        let item = pool.get(r).unwrap();
        assert_eq!(
            item.array("bytes").unwrap().1,
            &b"hello, world"[..t as usize]
        );
        assert_eq!(item.array("bytes").unwrap().0.shape, [t as u64]);
        assert_eq!(count(&item), i as u64);
        match note {
            "__none__" => assert!(item.metadata().is_none()),
            "__empty__" => assert_eq!(item.metadata(), Some(&b""[..])),
            other => assert_eq!(
                item.metadata().unwrap(),
                format!("i={i};label=req;note={other}").as_bytes()
            ),
        }
        state = item.resume_state().unwrap().to_vec();
    }
    assert_eq!(state, 4u64.to_le_bytes());
    pool.request(s, vec![]).unwrap();
    assert_eq!(count(&pool.get(s).unwrap()), 7);
    pool.close();
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn supports_64_arrays_including_bf16_resume_and_metadata() {
    let d = scratch("arrays64");
    let data = d.join("data");
    let mut pool = LocalPool::new(Head, &[("corpus".into(), data.as_path())]).unwrap();
    // 3 base arrays + 59 extra_arrays + resume_state + metadata = 64 arrays!
    let r = pool
        .register(
            1,
            vec![
                ("n".into(), Value::Int(4)),
                ("extra_arrays".into(), Value::Int(59)),
            ],
            &[("corpus", "hello.txt")],
        )
        .unwrap();
    pool.start(2).unwrap();
    let item = pool.get(r).unwrap();
    assert_eq!(item.arrays.len(), 64);
    assert_eq!(item.array("x_58").unwrap().1, 58u16.to_le_bytes());
    assert!(item.metadata().is_some());
    assert!(item.resume_state().is_some());
    pool.close();
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn rejects_item_metadata_when_max_metadata_len_is_zero() {
    struct UnbudgetedMetaSource;
    struct UnbudgetedMetaItem;
    impl Source for UnbudgetedMetaSource {
        fn max_layout(&self) -> Vec<ArraySpec> {
            vec![ArraySpec::new("a", DType::U8, &[1])]
        }
        fn next(&mut self, _: &Params) -> Result<Box<dyn Item>, String> {
            Ok(Box::new(UnbudgetedMetaItem))
        }
    }
    impl Item for UnbudgetedMetaItem {
        fn layout(&self) -> Vec<ArraySpec> {
            vec![ArraySpec::new("a", DType::U8, &[1])]
        }
        fn metadata(&self) -> Option<Vec<u8>> {
            Some(b"oops".to_vec())
        }
        fn fill(self: Box<Self>, batch: &mut BatchMut<'_>) -> Result<(), String> {
            batch.bytes_mut(0)[0] = 1;
            Ok(())
        }
    }
    let stream = Stream::new(Box::new(UnbudgetedMetaSource), false).unwrap();
    let err = stream.next(0).err().unwrap();
    assert!(err.contains("max_metadata_len"), "{err}");
}

#[test]
fn detached_fill_and_layout_checks() {
    let mut src = HeadSource {
        data: b"abc".to_vec(),
        label: "det".into(),
        salt: vec![],
        extra_arrays: 0,
        next: 7,
        fail_at: -1,
    };
    let item = fill_detached(&mut src).unwrap();
    assert_eq!(item.array("bytes").unwrap().1, b"abc");
    assert_eq!(item.arrays[1].offset, 64);
    assert_eq!(count(&item), 7);
    assert_eq!(item.metadata().unwrap(), b"i=7;label=det;note=");
    let item = next_detached(
        &mut src,
        vec![
            ("take".into(), Value::Int(2)),
            ("meta_note".into(), Value::Str("hi".into())),
        ],
    )
    .unwrap();
    assert_eq!(
        (item.array("bytes").unwrap().1, count(&item)),
        (&b"ab"[..], 8)
    );
    assert_eq!(item.metadata().unwrap(), b"i=8;label=det;note=hi");
    assert!(Layout::of(&[]).is_err());
    assert!(Layout::of(&[ArraySpec::new("../x", DType::U8, &[1])]).is_err());
    assert!(Layout::of(&[ArraySpec::new("x", DType::U64, &[u64::MAX, 2])]).is_err());
    let layout = Layout::of(&src.max_layout()).unwrap();
    let mut short = vec![0u8; 8];
    assert!(BatchMut::new(&mut short, &layout.arrays).is_none());
}
