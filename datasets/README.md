# Datasets

HDF5 demonstrations 不直接放進 Git repo。

目前流程會在 `~/IsaacLab/datasets` 產生資料，例如：

```text
gr1t2_quest2_pickplace_visuomotor.hdf5
gr1t2_quest2_exhaustpipe_highpd_visuomotor.hdf5
gr1t2_quest2_nutpour_highpd_visuomotor.hdf5
gr1t2_quest2_pickplace_visuomotor87878.hdf5
```

建議發佈方式：

```text
Git LFS                  小量或中等大小 HDF5
GitHub Release assets    附在 release 上給人下載
Hugging Face Datasets    較正式的大型資料集發佈
Google Drive / NAS       私人或實驗室內部分享
```

若使用 Git LFS：

```bash
git lfs install
git lfs track "*.hdf5"
git add .gitattributes datasets/*.hdf5
```

一般情況下，建議先只提交此 README 與錄製腳本。
