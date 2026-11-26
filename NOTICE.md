# Third-Party Model Notices

Clip Finder can optionally download and use the YAMNet ONNX model and its AudioSet class map. Neither asset is included in the application distribution.

- YAMNet ONNX conversion: `zeropointnine/yamnet-onnx`, pinned upstream revision `ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf`, licensed under Apache License 2.0. Source: https://huggingface.co/zeropointnine/yamnet-onnx
- AudioSet class map: TensorFlow Models repository, pinned upstream revision `c14bf9ad91962cf189f9f58db2132c06247fcd53`, licensed under Apache License 2.0. Source: https://github.com/tensorflow/models
- AudioSet class ontology: Google AudioSet, licensed under Creative Commons Attribution-ShareAlike 4.0 International. Source: https://research.google.com/audioset/

The `signals-fetch-model yamnet` command displays the pinned sources, licenses, and expected download size before asking for installation confirmation. Review the applicable upstream license terms before use or redistribution.