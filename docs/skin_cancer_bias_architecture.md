# Skin Cancer Bias — Architecture (Mermaid)

Use in GitHub, Notion, or paste into tools that render Mermaid.

```mermaid
flowchart TB
    subgraph SOURCE["Source data"]
        HAM["HAM10000_classify<br/>light only · 8,012 / 2,003"]
        BASE["Parent models/<br/>9 baseline .pt checkpoints"]
    end

    subgraph SYNTH["Skin-tone synthesis"]
        LAB["recolor_skin_lab.py<br/>Otsu + LAB Fitzpatrick VI"]
        DARK["HAM10000_classify_dark<br/>dark val stress test"]
        COMB["combine_classify_datasets.py"]
        CMB["HAM10000_classify_combined<br/>16,024 / 4,006"]
    end

    subgraph AUG["Augmentation variants"]
        A0["combined no aug"]
        A1["combined_aug_v1<br/>112k / 28k"]
        A2["combined_aug_v2<br/>75k / 19k"]
    end

    subgraph TRAIN["Training (Ultralytics YOLO classify)"]
        BL["Baseline ×9<br/>YOLOv8 · YOLO11 · YOLO26<br/>no aug · aug v1 · aug v2<br/>light-only HAM10000"]
        CB["Combined ×9<br/>same grid<br/>light+dark data<br/>trained_results/*/best.pt"]
    end

    subgraph EVAL["Fair evaluation"]
        FAIR["eval_fair_18models.py<br/>18 checkpoints → same light & dark val"]
        STRESS["eval_skin_tone_comparison.py<br/>9 baseline on light vs dark"]
    end

    subgraph OUT["Outputs"]
        RES["results/*.csv · *.png"]
        TR["trained_results/<br/>weights · confusion matrices"]
        PAPER["docs/ research paper"]
    end

    HAM --> LAB --> DARK
    HAM --> COMB --> CMB
    CMB --> A0 & A1 & A2
    HAM --> BL
    BASE --> BL
    A0 & A1 & A2 --> CB
    BL --> FAIR & STRESS
    CB --> FAIR
    FAIR --> RES
    STRESS --> RES
    CB --> TR
    FAIR --> PAPER
```
