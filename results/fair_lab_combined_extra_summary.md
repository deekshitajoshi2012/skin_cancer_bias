# Light-only checkpoints on extra validation splits

Device: `mps`  
Batch: 32  

| Architecture | Aug | Split | N | Top-1 | Macro P | Macro R |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| YOLOv8 | No aug | combined_lab | 4006 | 0.881 | 0.854 | 0.744 |
| YOLOv8 | No aug | combined_qwen | 4006 | 0.871 | 0.850 | 0.735 |
| YOLOv8 | Aug v1 | combined_lab | 4006 | 0.871 | 0.862 | 0.705 |
| YOLOv8 | Aug v1 | combined_qwen | 4006 | 0.872 | 0.862 | 0.722 |
| YOLOv8 | Aug v2 | combined_lab | 4006 | 0.841 | 0.739 | 0.787 |
| YOLOv8 | Aug v2 | combined_qwen | 4006 | 0.815 | 0.709 | 0.781 |
| YOLO11 | No aug | combined_lab | 4006 | 0.860 | 0.812 | 0.711 |
| YOLO11 | No aug | combined_qwen | 4006 | 0.842 | 0.797 | 0.694 |
| YOLO11 | Aug v1 | combined_lab | 4006 | 0.877 | 0.862 | 0.715 |
| YOLO11 | Aug v1 | combined_qwen | 4006 | 0.874 | 0.855 | 0.714 |
| YOLO11 | Aug v2 | combined_lab | 4006 | 0.854 | 0.771 | 0.770 |
| YOLO11 | Aug v2 | combined_qwen | 4006 | 0.830 | 0.761 | 0.765 |
| YOLOv26 | No aug | combined_lab | 4006 | 0.880 | 0.859 | 0.747 |
| YOLOv26 | No aug | combined_qwen | 4006 | 0.872 | 0.845 | 0.733 |
| YOLOv26 | Aug v1 | combined_lab | 4006 | 0.878 | 0.872 | 0.730 |
| YOLOv26 | Aug v1 | combined_qwen | 4006 | 0.879 | 0.869 | 0.734 |
| YOLOv26 | Aug v2 | combined_lab | 4006 | 0.851 | 0.773 | 0.791 |
| YOLOv26 | Aug v2 | combined_qwen | 4006 | 0.829 | 0.768 | 0.788 |
