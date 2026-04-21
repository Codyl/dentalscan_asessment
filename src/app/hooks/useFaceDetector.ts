import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";
import { useEffect, useState } from "react";

const useFaceDetector = () => {

  const [faceDetector, setFaceDetector] = useState<FaceDetector | null>(null);

  async function initFaceDetector() {
    const vision = await FilesetResolver.forVisionTasks(
      // path/to/wasm/root
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
    );
    const facedetector = await FaceDetector.createFromModelPath(
      vision,
      "/models/blaze_face_short_range.tflite"
    );
    await facedetector.setOptions({ runningMode: "VIDEO" });
    setFaceDetector(facedetector);
  }

  useEffect(() => {
    initFaceDetector();
  }, []);
  
  return {
    faceDetector,
  };
};

export default useFaceDetector;