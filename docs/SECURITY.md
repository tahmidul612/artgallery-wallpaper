# Security Policy

## Supported versions

This project is in early development (`0.x`). Security fixes are applied to the
latest release on the `main` branch only.

| Version | Supported |
| --- | --- |
| latest `main` | Yes |
| older releases | No |

## Reporting a vulnerability

Please **do not** report security vulnerabilities through public GitHub issues,
discussions, or pull requests.

Instead, report them privately using GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability):
open the repository's **Security** tab and choose **Report a vulnerability**.

When reporting, please include:

- a description of the vulnerability and its impact,
- the steps required to reproduce it,
- the affected version or commit, and
- any suggested remediation, if you have one.

You can expect an initial acknowledgement within a few days. We will keep you
informed as we investigate and work on a fix, and we will credit you in the
release notes unless you prefer to remain anonymous.

## Handling secrets

This project reads optional API keys (`OPENAI_API_KEY`, `GOOGLE_API_KEY` /
`GEMINI_API_KEY`, `HF_TOKEN`) from the environment or a local `.env` file. The
`.env` file is gitignored — never commit real keys. If you believe a key has been
exposed in the repository's history, rotate it immediately and report it through
the channel above.
