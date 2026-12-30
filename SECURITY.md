# Security and disclosure

Never mount a private pack in Studio, public CI or a web server. Store it outside the repository with restricted permissions. Only transfer an approved aggregate using the [release workflow](docs/leaderboard.md). Treat the local inference daemon as a trusted recipient and disable cloud forwarding.

Security fixes target the current main branch. For suspected vulnerabilities, use [private vulnerability reporting](https://github.com/shanmukh05/TensorBench/security/advisories/new) if enabled. Otherwise contact the [maintainer](https://github.com/shanmukh05) privately. If no private channel is available, ask for one in a public issue without sharing technical details. Include the affected commit, operating system, expected boundary, impact and a minimal sanitized reproduction. Never include a real key or confidential model output.

## Trust boundaries

- Review a checkout before running it. Python verifiers, generators and custom model adapters execute as trusted project code, including during catalog validation. Run unknown contributions only in disposable, unprivileged environments without credentials. Keep fork CI free of secrets.
- Treat candidate code, tool output, screenshots, URLs and rendered artifacts as untrusted. Code execution uses platform-specific restrictions where available. Use a separate disposable machine or VM with resource limits and controlled egress for untrusted submissions. Do not mount your home directory or cloud credentials. Browser tasks may fetch approved external libraries.
- Keep Studio bound to loopback on a trusted machine. It exposes local results and has interactive controls that can incur charges. The evaluation bearer token protects the multi-task execution route only. It does not make Studio a public service.
- Store API keys in environment variables or ignored environment files. Review model base URLs and adapters before loading credentials. If a secret is exposed, revoke or rotate it immediately and review provider usage.
- The candidate provider receives the prompt and inputs. Judges can receive outputs, verifier information and screenshots. Run directories, exports and hosted datasets can contain sensitive prompts, reasoning, responses and traces. Inspect them before sharing. Explicit screenshot staging can make images public.
