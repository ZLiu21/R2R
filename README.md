# [From Retrieval to Recognition: Knowledge-Enhanced Post-training of Time Series Foundation Models for Classification](https://openreview.net/pdf?id=yqUEv3yP3e)

This is the training code for our paper **From Retrieval to Recognition: Knowledge-Enhanced Post-training of Time Series Foundation Models for Classification** (NeurIPS-26).

## 🧭 Abstract

 Time series foundation models (TSFMs) have achieved notable progress in classification tasks through large-scale pretraining. However, their post-training practice mainly focuses on implicit parameter fine-tuning, where task-relevant information is entangled with abundant irrelevant knowledge in vast parameter spaces. This may hinder TSFMs from precisely activating useful knowledge for downstream classification. To this end, we propose Retrieval-to-Recognition (R2R), a plug-and-play post-training paradigm that adapts pretrained TSFMs to time series classification. Rather than pretraining a new foundation model, R2R improves how existing TSFMs are post-trained: it introduces a decoupled query encoder to extract discriminative patterns and retrieve instance-level numerical knowledge from a constructed knowledge base. The retrieved explicit knowledge is then fused with the TSFM’s implicit parametric embeddings, enabling joint knowledge transfer at both the parameter and feature levels. In this way, R2R allows TSFMs to recall task-relevant patterns learned during pretraining, improving the efficiency of knowledge utilization in downstream classification transfer. Experiments on 158 time series datasets show that R2R consistently improves the classification performance of state-of-the-art TSFMs. Ablation and knowledge-enhanced studies further validate the effectiveness of the proposed framework.
<p align="center">
    <img src="pictures/R2R_TSFM_model.png" width="1000" align="center">
</p>

---

## 📂 Datasets

R2R is evaluated on **128 UCR datasets**, **30 additional datasets**, and **10 UEA multivariate datasets**.

**Download Links:**
- **UCR Archive (128 datasets):** [UCRArchive_2018.zip](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCRArchive_2018.zip)
- **30 Additional Datasets:** [Google Drive](https://drive.google.com/file/d/1vuh6mgNrNKjHr9MMRQP0J0_gGA4dE7E3/view?usp=sharing)
- **UEA Archive (30 datasets, 10 used):** [Multivariate2018_arff.zip](http://www.timeseriesclassification.com/Downloads/Archives/Multivariate2018_arff.zip)

Please refer to **page 13** of the [PDF](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/BriefingDocument2018.pdf) document for the password to access the zipped file of the UCR archive (128 datasets).

The 10 UEA datasets are CharacterTrajectories, DuckDuckGeese, EigenWorms, FaceDetection, HandMovementDirection, Handwriting, MotorImagery, NATOPS, SelfRegulationSCP2, and SpokenArabicDigits.

---

### 🔹 Knowledge Base

R2R retrieves from a class-balanced knowledge base of **100K samples**:

- **Knowledge Base (100K samples):** [Google Drive](https://drive.google.com/drive/folders/1tswj5R12GIfpzMONN0RSK3Qwvi8akQLa?usp=drive_link)

Place it as `./source_load_all_bal_10/source_data.dat`, or set `--source_dir` to its parent directory.

---

## 🚀 Getting Started

### 🎯 Fine-tuning (128 UCR datasets)

To fine-tune a pre-trained UniShape or Mantis model with R2R for downstream classification:

```bash
python main_r2r_finetune_unishape.py --dataset CBF --your_args_here
python main_r2r_finetune_mantis.py --dataset CBF --your_args_here
```

Refer to [`main_r2r_finetune_unishape.py`](main_r2r_finetune_unishape.py) and [`main_r2r_finetune_mantis.py`](main_r2r_finetune_mantis.py) for fine-tuning options, and to [`scripts/ucr128_r2r_unishape.sh`](scripts/ucr128_r2r_unishape.sh) and [`scripts/ucr128_r2r_mantis.sh`](scripts/ucr128_r2r_mantis.sh) for all 128 datasets.

---

### 🧬 Multivariate Classification (10 UEA datasets)

To fine-tune R2R + UniShape on multivariate time series:

```bash
python main_r2r_unishape_10uea.py --datasets NATOPS --your_args_here
```

See [`main_r2r_unishape_10uea.py`](main_r2r_unishape_10uea.py) for all available arguments and [`scripts/uea10_r2r_unishape.sh`](scripts/uea10_r2r_unishape.sh) for all 10 datasets.

---

### 🧩 Zero-shot Evaluation (30 additional datasets)

To perform zero-shot classification using R2R and a pre-trained UniShape model:

```bash
python main_r2r_zeroshot.py --dataset Tools --your_args_here
```

For full options, see [`main_r2r_zeroshot.py`](main_r2r_zeroshot.py) and [`scripts/addition30_r2r_zeroshot.sh`](scripts/addition30_r2r_zeroshot.sh).

Test accuracy and training time of every run are appended to a CSV file under `./result/` (set by `--save_path`).

---

## ❤️ Acknowledgements

This codebase is inspired by the following repositories:

* **UniShape:** [https://github.com/ZLiu21/UniShape](https://github.com/ZLiu21/UniShape)
* **Mantis:** [https://github.com/vfeofanov/mantis](https://github.com/vfeofanov/mantis)

---

## 📖 Citation

If you find this work useful, please cite our papers:

```bibtex
@inproceedings{liu2026r2r,
  title={From Retrieval to Recognition: Knowledge-Enhanced Post-training of Time Series Foundation Models for Classification},
  author={Liu, Zhen and Wang, Yucheng and Du, Yingpeng and Wei, Tianjun and Ma, Qianli and Wu, Min and Zhang, Jie and Sun, Zhu},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026}
}
```

```bibtex
@inproceedings{liu2026unishape,
  title={A Unified Shape-Aware Foundation Model for Time Series Classification},
  author={Zhen Liu and Yucheng Wang and Boyuan Li and Junhao Zheng and Emadeldeen Eldele and Min Wu and Qianli Ma},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  pages={23972--23980},
  year={2026}
}
```
