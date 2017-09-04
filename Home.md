# Overview
Netlib is a machine-learning framework research project written almost entirely in Swift with a small amount of C code to interface with cuDNN, Cuda, and other legacy system libraries. 
The project goals are:
* Simplify the model development process so average engineers are able to successfully create and deploy models directly in their applications
* Discover methods to directly leverage standard application libraries and development tools (Cocoa, Xcode, etc.)
* Make it possible to create reusable learned functions that can be stored in a database and later used “as is” or aggregated to form more complex models.
* Develop a faster execution model to reduce training times and speed up hypothesis testing
* Create an architecture that can support all data types and allow them to be combined into mixed models (image, audio, motion, etc.)
* Create valuable new IP, and identify opportunities for additional IP exploration

# Swiftness
Netlib has been developed while the Swift language and tools have been evolving. Several design decisions have been made along the way that are not ideally Swifty in order to work around compiler crashes, lldb crashes, runtime library crashes, unimplemented Foundation features on Linux, and performance problems. Most problems have been related to generics, protocols, and protocol extensions. In most cases, implementing objects as Swift classes allowed a work around for problems.

