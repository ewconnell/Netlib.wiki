# Language
The Swift language was chosen for
* Host portability
* Compact language representation
* High performance code generation
* Interactive playground environment for scripting similar to python
* Unlike Python or C++, it will allow models to be directly connected to UI code

## Scripting
Caffe2 and TensorFlow rely on python to provide an environment for testing and experimentation. Python and all of the required support packages have disadvantages:
* Bigger and slower than compiled code
* Require the user to learn another language, non-standard app libraries, and tools
* Require the user to install and configure many dependent packages
* Cannot be directly integrated with the application

At the moment, Core ML addresses many of these problems by splitting apart training and deployment. This is a reasonable intermediate step until CoreML can offer it’s own training support. In the meantime, certain applications that could do online training locally will be precluded.

Since Netlib is pure Swift, experimentation can be done using Swift playgrounds and apps be be built to leverage all of the iOS/MacOS libraries for visualization and custom UI. New insights and productivity can be achieved if first rate UI applications are built taking full advantage of app libraries. I don't believe Python can ever effectively be used in this way.
