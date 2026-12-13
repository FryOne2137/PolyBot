# PolyEnv actor-only search

The PolyEnv patch is based on revision `9e82192f7eb0d9daa1cda8152673b371dcc2aba4`. It provides checked public stepping, masked actor-only search and public observation parity for the native tree. Apply it in a fresh PolyEnv checkout before running `scripts/evaluate.py --mode mcts-turn-reply` or a benchmark with `--require-native-actor-search`.

Run these commands from the PolyBot repository in PowerShell, with the PolyBot environment active. A Windows C++ toolchain is required to build the Python extension.

```powershell
git clone --config core.autocrlf=false https://github.com/FryOne2137/PolyEnv.git ../PolyEnv-mcts-fix
git -C ../PolyEnv-mcts-fix checkout --detach 9e82192f7eb0d9daa1cda8152673b371dcc2aba4
git -C ../PolyEnv-mcts-fix apply (Join-Path $PWD 'integrations/polyenv-actor-only.patch')
python -m pip install --force-reinstall --no-deps ../PolyEnv-mcts-fix
```

Verify the installed extension from the active PolyBot environment.

```powershell
python -c "from PolyEnv import SelfPlayPool; assert hasattr(SelfPlayPool, 'submit_actor_beliefs') and hasattr(SelfPlayPool, 'clear_actor_search') and hasattr(SelfPlayPool, 'step_public_into_checked')"
```
