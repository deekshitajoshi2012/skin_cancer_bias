# Light-only checkpoints on extra validation splits

Device: `mps`  
Batch: 32  

| Architecture | Aug | Split | N | Top-1 | Macro P | Macro R |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| YOLOv8 | No aug | qwen_dark | 2003 | 0.725 | 0.680 | 0.427 |
| YOLOv8 | No aug | qwen_dark | 2003 | 0.858 | 0.835 | 0.709 |
| YOLOv8 | No aug | qwen_dark | 2003 | 0.866 | 0.814 | 0.704 |
| YOLOv8 | Aug v1 | qwen_dark | 2003 | 0.716 | 0.655 | 0.385 |
| YOLOv8 | Aug v1 | qwen_dark | 2003 | 0.865 | 0.853 | 0.712 |
| YOLOv8 | Aug v1 | qwen_dark | 2003 | 0.877 | 0.845 | 0.731 |
| YOLOv8 | Aug v2 | qwen_dark | 2003 | 0.638 | 0.478 | 0.601 |
| YOLOv8 | Aug v2 | qwen_dark | 2003 | 0.771 | 0.657 | 0.749 |
| YOLOv8 | Aug v2 | qwen_dark | 2003 | 0.827 | 0.720 | 0.775 |
| YOLO11 | No aug | qwen_dark | 2003 | 0.664 | 0.596 | 0.281 |
| YOLO11 | No aug | qwen_dark | 2003 | 0.811 | 0.769 | 0.642 |
| YOLO11 | No aug | qwen_dark | 2003 | 0.862 | 0.823 | 0.711 |
| YOLO11 | Aug v1 | qwen_dark | 2003 | 0.711 | 0.651 | 0.371 |
| YOLO11 | Aug v1 | qwen_dark | 2003 | 0.868 | 0.844 | 0.695 |
| YOLO11 | Aug v1 | qwen_dark | 2003 | 0.880 | 0.856 | 0.731 |
| YOLO11 | Aug v2 | qwen_dark | 2003 | 0.589 | 0.484 | 0.528 |
| YOLO11 | Aug v2 | qwen_dark | 2003 | 0.798 | 0.736 | 0.746 |
| YOLO11 | Aug v2 | qwen_dark | 2003 | 0.826 | 0.736 | 0.767 |
| YOLOv26 | No aug | qwen_dark | 2003 | 0.698 | 0.569 | 0.411 |
| YOLOv26 | No aug | qwen_dark | 2003 | 0.860 | 0.824 | 0.703 |
| YOLOv26 | No aug | qwen_dark | 2003 | 0.879 | 0.860 | 0.743 |
| YOLOv26 | Aug v1 | qwen_dark | 2003 | 0.688 | 0.527 | 0.413 |
| YOLOv26 | Aug v1 | qwen_dark | 2003 | 0.872 | 0.857 | 0.712 |
| YOLOv26 | Aug v1 | qwen_dark | 2003 | 0.877 | 0.843 | 0.729 |
| YOLOv26 | Aug v2 | qwen_dark | 2003 | 0.390 | 0.377 | 0.619 |
| YOLOv26 | Aug v2 | qwen_dark | 2003 | 0.793 | 0.743 | 0.767 |
| YOLOv26 | Aug v2 | qwen_dark | 2003 | 0.849 | 0.759 | 0.781 |
