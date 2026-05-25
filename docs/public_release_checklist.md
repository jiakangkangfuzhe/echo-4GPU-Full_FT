# Public Release Checklist

Before pushing this repository to GitHub, check the following items:

- [ ] No private server IPs.
- [ ] No usernames or passwords.
- [ ] No HuggingFace/W&B/API tokens.
- [ ] No private dataset files.
- [ ] No model weights or checkpoints.
- [ ] No raw logs containing private information.
- [ ] README explains that this is a cleaned public release.

Useful local checks:

```bash
grep -R "hf_" . || true
grep -R "wandb" . || true
grep -R "token" . || true
grep -R "password" . || true
grep -R "210\." . || true
```
