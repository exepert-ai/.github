# Contributing to EXEPERT AI projects

Thank you for helping. This guide applies to every repository in the
`exepert-ai` organization, unless a repository has its own `CONTRIBUTING.md`.

## Before you start

- **Small fixes** (typos, docs, a clear bug with a test): open a pull request.
- **Anything larger** (a new feature, a new adapter or environment, a change to
  an output format): open an issue first, so we can agree on the shape before
  you spend time on it.
- Check the open issues and pull requests, so two people don't build the same
  thing.

## Pull requests

1. Fork the repository and branch from `main`.
2. Keep a pull request to one change. Several small ones are easier to review
   than one large one.
3. Add or update tests for what you change. CI runs the repository's own
   checks (formatting, lints, tests) on Linux, Windows and macOS.
4. Update the README and the changelog when behaviour or output changes.
5. Sign off every commit (see below).

## Sign-off (DCO)

We use the [Developer Certificate of Origin](https://developercertificate.org/)
instead of a CLA. Signing off a commit means you certify that you wrote the
change, or otherwise have the right to submit it under the project's licence.

Add the sign-off with `git commit -s`. It adds a line like this to the commit
message:

```text
Signed-off-by: Your Name <you@example.com>
```

Forgot? Sign off the last commit with `git commit --amend -s`, or every commit
on a branch with `git rebase --signoff main`, then force-push your branch. CI
checks every commit in a pull request.

## Data and privacy

Several projects read data from your machine, such as agent transcripts. Never
put real data in tests, fixtures, issues or screenshots: no prompts, file
paths, names, hosts, tokens or session ids from your own work. Write synthetic
fixtures by hand.

## Security issues

Don't open a public issue. See [SECURITY.md](SECURITY.md).

## Conduct

Everyone taking part follows our [Code of Conduct](CODE_OF_CONDUCT.md).
