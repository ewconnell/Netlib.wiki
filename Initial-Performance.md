Netlib, Caffe2, and TensorFlow all use NVIDIA Cuda and cuDNN to schedule work on the GPU. Caffe2 and TensorFlow are not as efficient as they could be, and require a significant amount of CPU time to schedule work on the GPU. As GPU performance increases, a significant GPU utilization gap forms due to framework overhead on the CPU.

Image and video applications have large feature vectors, but I believe there are also a vast number of applications that have relatively small feature vectors. In any case a more efficient framework will have lower host requirements and lower power consumption.  This will become increasingly important as faster GPUs emerge, such as Volta. A more efficient framework will lessen the need to upgrade the host to keep pace.

A new driver model will be crucial for the future, because too much time is wastefully being spent repeatedly encoding the same instructions per inference/training iteration. Apple's Metal driver model appears to be a display list type of approach, where the app encodes instructions once and then repeatedly executes them as a batch operation. This will have a tremendous efficiency impact and hopefully will be supported by NVIDIA in the near future.

Below is a performance comparison for MNIST training, with Netlib showing a 4X performance advantage.  
Test system:
* Ubuntu 16.04
* Xeon 3.4ghz 6 core
* 32gb RAM
* NVIDIA Pascal Titan Xp
* 512gb m.2 SSD

All three test cases are evaluating the same model architecture. Training iterations: 10,000, test interval: 500. 
SGD settings varied, but didn’t seem to have any impact on execution times.


It’s interesting to note that TensorFlow has a higher utilization than Caffe2 but also takes the most time of the three. This seems to imply it schedules work faster than Caffe2, but also requires the GPU to do more work for the same result.
