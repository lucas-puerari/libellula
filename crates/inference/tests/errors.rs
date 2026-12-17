use libellula_inference::{Error, Options, Prompt, generate};
use std::path::Path;

fn options(threads: usize) -> Options {
    Options {
        memory: 1 << 20,
        threads,
        ..Options::default()
    }
}

#[test]
fn errors_say_whether_the_request_or_the_model_is_at_fault() {
    // Errors cross threads and fit `Box<dyn Error + Send + Sync>`.
    fn shareable<T: Send + Sync + 'static>() {}
    shareable::<Error>();

    let missing = Path::new("no-such-model.gguf");
    let error = generate(missing, Prompt::Ids(&[0]), 1, options(0)).unwrap_err();
    assert!(matches!(error, Error::Request(_)), "{error:?}");
    assert_eq!(error.to_string(), "threads must be in 1..=64");

    let error = generate(missing, Prompt::Ids(&[0]), 1, options(1)).unwrap_err();
    assert!(matches!(error, Error::Io(_)), "{error:?}");

    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), b"not a model").unwrap();
    let error = generate(file.path(), Prompt::Ids(&[0]), 1, options(1)).unwrap_err();
    assert!(matches!(error, Error::Model(_)), "{error:?}");
    assert!(error.to_string().contains("GGUF"), "{error}");
    // A file that ends inside the header is a failed read.
    std::fs::write(file.path(), b"GG").unwrap();
    let error = generate(file.path(), Prompt::Ids(&[0]), 1, options(1)).unwrap_err();
    assert!(matches!(error, Error::Io(_)), "{error:?}");

    assert!(matches!(Error::from("bad"), Error::Model(m) if m == "bad"));
}
