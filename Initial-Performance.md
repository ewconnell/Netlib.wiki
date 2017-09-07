Netlib, Caffe2, and TensorFlow all use NVIDIA Cuda and cuDNN to schedule work on the GPU. Caffe2 and TensorFlow are not as efficient as they could be, and require a significant amount of CPU time to schedule work on the GPU. As GPU performance increases, a significant GPU utilization gap forms due to framework overhead on the CPU.

Image and video applications have large feature vectors, but I believe there are also a vast number of applications that have relatively small feature vectors. In any case a more efficient framework will have lower host requirements and lower power consumption.  This will become increasingly important as faster GPUs emerge, such as Volta. A more efficient framework will lessen the need to upgrade the host to keep pace.

A new driver model will be crucial for the future, because too much time is wastefully being spent repeatedly encoding the same instructions per inference/training iteration. Apple's Metal driver model appears to be a display list type of approach, where the app encodes instructions once and then repeatedly executes them as a batch operation. This will have a tremendous efficiency impact and hopefully will be supported by NVIDIA in the near future.

Below is a performance comparison for MNIST training, with Netlib showing a 4X performance advantage. Networking was turned off during the test to avoid random system overhead.

Test system:
* Ubuntu 16.04
* Xeon 3.4ghz 6 core
* 32gb RAM
* NVIDIA Pascal Titan Xp
* 512gb m.2 SSD

All three test cases are evaluating the same model architecture. Training iterations: 10,000, test interval: 500. 
SGD settings varied, but didn’t seem to have any impact on execution times.

|            | Peak GPU utilization | Mean training time |
| ---------- |:--------------------:| :-----------------:|
| Caffe2     | 45%                  |           31.3 sec |
| TensorFlow | 68%                  |           31.2 sec |
| Netlib     | 92%                  |            7.5 sec |

It’s interesting to note that TensorFlow has a higher GPU utilization than Caffe2 but requires the same amount of time, which seems to imply it uses the GPU less efficiently.

### Result Accuracy
There is an inconsistency with training accuracy. I suspect it's related to variations in the SGD update method and needs to be investigated further.

|            | validation set accuracy |
| ---------- |:-----------------------:|
| Caffe1     | 94.8%                   |
| Netlib     | 96.5%                   |
| Caffe2     | 98.9%                   |
| TensorFlow | 98.9%                   |
