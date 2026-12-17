# Security policy

## Supported versions

Libellula is in beta. Only the latest release and `main` receive fixes.

## Scope

Libellula reads model files that may come from anyone: GGUF files, safetensors headers, ONNX protobuf graphs and external data, `config.json` and `tokenizer.json`. A crafted file that makes Libellula read or write out of bounds, allocate without bound, hang or crash instead of returning an error is a vulnerability. So is a problem in a release archive or in the scripts it ships.

Wrong or poor text from a valid model is a bug: report it as an issue.

## Reporting

Report a vulnerability privately through [GitHub's private vulnerability reporting](https://github.com/lucas-puerari/libellula/security/advisories/new), not in a public issue. Include the Libellula version, the platform and, if you can, the smallest file that triggers the problem.

Libellula is maintained by one person on a best-effort basis. Replies come in the advisory thread, and a fix is released before the advisory is published.
