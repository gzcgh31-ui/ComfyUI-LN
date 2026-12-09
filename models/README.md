# models/

本文件夹存放 LN-人脸自动矫正与 LN-面部对齐节点使用的离线模型文件。

- `shape_predictor_5_face_landmarks.dat`：dlib 5 点人脸关键点模型
  （双眼 4 点 + 鼻尖 1 点），由 Davis King 的 dlib 项目发布，
  许可证为 Boost Software License 1.0，允许随软件分发。
  官方下载：http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2
  许可证全文与出处说明见插件根目录 `THIRD_PARTY_NOTICES.md`。

GitHub 仓库不随包分发该二进制文件：ComfyUI-Manager 安装时由 install.py
下载，手动安装时首次使用人脸节点会自动下载到本文件夹，之后离线运行。
删除它会在下次使用时重新下载。
