# Light-only checkpoints on extra validation splits

Device: `cpu`  
Batch: 8  

| Architecture | Aug | Split | N | Top-1 | Macro P | Macro R |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| YOLOv8 | No aug | combined_lab | 4006 | 0.799 | 0.747 | 0.562 |
| YOLOv8 | No aug | combined_qwen | 4006 | 0.808 | 0.747 | 0.605 |
| YOLOv8 | Aug v1 | combined_lab | 4006 | 0.790 | 0.748 | 0.538 |
| YOLOv8 | Aug v1 | combined_qwen | 4006 | 0.803 | 0.761 | 0.577 |
| YOLOv8 | Aug v2 | combined_lab | 4006 | 0.732 | 0.545 | 0.662 |
| YOLOv8 | Aug v2 | combined_qwen | 4006 | 0.764 | 0.595 | 0.707 |
| YOLO11 | No aug | combined_lab | 4006 | 0.775 | 0.715 | 0.517 |
| YOLO11 | No aug | combined_qwen | 4006 | 0.773 | 0.734 | 0.522 |
| YOLO11 | Aug v1 | combined_lab | 4006 | 0.787 | 0.773 | 0.531 |
| YOLO11 | Aug v1 | combined_qwen | 4006 | 0.800 | 0.793 | 0.564 |
| YOLO11 | Aug v2 | combined_lab | 4006 | 0.721 | 0.579 | 0.655 |
| YOLO11 | Aug v2 | combined_qwen | 4006 | 0.741 | 0.627 | 0.675 |
| YOLOv26 | No aug | combined_lab | 4006 | 0.789 | 0.692 | 0.582 |
| YOLOv26 | No aug | combined_qwen | 4006 | 0.802 | 0.717 | 0.608 |
| YOLOv26 | Aug v1 | combined_lab | 4006 | 0.741 | 0.604 | 0.549 |
| YOLOv26 | Aug v1 | combined_qwen | 4006 | 0.758 | 0.621 | 0.558 |
| YOLOv26 | Aug v2 | combined_lab | 4006 | 0.588 | 0.489 | 0.655 |
| YOLOv26 | Aug v2 | combined_qwen | 4006 | 0.641 | 0.492 | 0.706 |
