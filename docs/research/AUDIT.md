# Pesquisa e escolhas

| Item | Decisão | Motivo |
|---|---|---|
| Emulador | BizHawk 2.11.1 (EmuHawk), núcleo Snes9x (padrão da versão, fixado no config) | API Lua oficial com socket, memória nomeada, savestate, frameadvance, joypad por porta; MIT; ativo |
| Ponte | Script Lua próprio (`src/lua/bridge.lua`) | `bizhook` (PyPI) e `birds-eye` cobrem só parte da API; protocolo próprio permite porta única, watchdog e QUIT |
| ML base | NumPy, OpenCV headless 5.1, Gymnasium 1.4 (travados no `uv.lock`) | Leves, sem GPU; suficientes para percepção e ambiente |
| ML pesado | PyTorch 2.14.1+cu130, Stable-Baselines3 2.9.2 (extra `ml`, índice CUDA oficial do PyTorch) | PPO com CNN na RTX 4090; driver 621 suporta CUDA 13; instalado com autorização do dono |
| Instalação do BizHawk | Zip portátil do release 2.11.1 fora do repositório (`%LOCALAPPDATA%`), SHA-256 conferido com o digest do GitHub | Sem instalador nem admin; fora do repositório |

Nenhum código externo foi copiado para este repositório. Nenhuma ROM, BIOS ou savestate foi baixado.
