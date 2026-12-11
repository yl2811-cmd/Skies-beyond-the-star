# KX219 运行环境核对（2026-12-11）

用 `~/Library/Application Support/SKBS/KX218B-spock-20261211/venv`（cpython 3.11.16）。环境只读使用，不改动。启动器 `~/Library/Application Support/SKBS/KX219-20261211/` 将另放一份，不用 Codex 的 run.sh。

逐个文件对照 pip 安装记录（dist-info/RECORD）里的 SHA-256：

| 包 | 版本 | 一致 | 不一致 |
|---|---|---|---|
| spock | 2.1.1 | 98 | 0；也没有记录之外多出的文件 |
| rebound | 4.6.0 | 38 | 0 |
| torch | 2.15.0 | 13,064 | 0 |
| numpy | 2.4.6 | 1,041 | 0 |
| celmech | 1.5.8 | 26 | 0 |
| xgboost | 2.1.4 | 38 | 1（`dist-info/WHEEL`，只是安装元数据，不含代码） |

结论：venv 里的 SPOCK 就是原版 2.1.1，与 GitHub 标签 `kx218b-v0.0.0` 保存的原版发行包同版本，未被改动。
