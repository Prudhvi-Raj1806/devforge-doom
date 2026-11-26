# Extra free compute: run more training anywhere

Bundle: `~/Yugaantar/doom_bundle.tgz` (5.8 MB). It contains the code, 600 training maps and our best checkpoint (`remote/init.pt`).
Each box continues PPO from that checkpoint on its own. In the morning we benchmark every returned `*_latest.pt` on the held-out maps and keep the best one.

## Teammate's M2 (best free option: 8 cores, no session limits)
```sh
# copy doom_bundle.tgz to the M2 (AirDrop), then:
cd ~ && tar xzf doom_bundle.tgz && cd doom
python3 -m venv .venv && source .venv/bin/activate
caffeinate -imsu &   # keep it awake; keep it plugged in
bash remote/run_remote.sh ~/doom_out 11
```
AirDrop `~/doom_out/*_latest.pt` back to Sanskar's Mac.

## Kaggle notebook (CPU)
1. kaggle.com → New Notebook. Settings: Accelerator **None**, Internet **On**. Phone verification is needed for internet.
2. Add data → Upload → `doom_bundle.tgz` (creates a dataset).
3. One cell:
```python
!cp /kaggle/input/*/doom_bundle.tgz /kaggle/working/ 2>/dev/null || find /kaggle/input -name "*.tgz"
!cd /kaggle/working && tar xzf doom_bundle.tgz && bash doom/remote/run_remote.sh /kaggle/working/out 11
```
4. To keep it running without the tab: **Save Version → Save & Run All (Commit)**. When it finishes, download `out/*_latest.pt` from the version's Output tab.

## Google Colab
1. Put `doom_bundle.tgz` in Google Drive → `MyDrive/doom/`.
2. Runtime: CPU. Cells:
```python
from google.colab import drive; drive.mount('/content/drive')
!cp /content/drive/MyDrive/doom/doom_bundle.tgz /content/ && cd /content && tar xzf doom_bundle.tgz
!cd /content && bash doom/remote/run_remote.sh /content/drive/MyDrive/doom/out 11
```
Checkpoints land in Drive every 10 minutes, so a disconnect loses at most 10 minutes. Keep the tab open; free Colab drops idle sessions.

## GitHub Codespaces
Create a codespace on any repo, choosing the largest free machine. Upload the tgz, then run the M2 commands (Linux, no caffeinate).

## Bringing results back (Sanskar's Mac)
```sh
cd ~/Yugaantar/doom && mkdir -p checkpoints/remote && mv ~/Downloads/*_latest.pt checkpoints/remote/
for f in checkpoints/remote/*.pt; do n=$(basename $f .pt); sh training/eval_ckpt.sh $f $n 4; done
```
