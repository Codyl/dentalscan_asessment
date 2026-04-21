import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { useEffect, useRef, useState } from "react";

/** Hosted model asset from MediaPipe model zoo (see @mediapipe/tasks-vision README). */
const FACE_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

export default function useFaceLandmarker() {
  const [faceLandmarker, setFaceLandmarker] = useState<FaceLandmarker | null>(null);
  const instanceRef = useRef<FaceLandmarker | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function initFaceLandmarker() {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
      );
      const landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: FACE_LANDMARKER_MODEL, delegate: "GPU" },
        runningMode: "VIDEO",
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFacialTransformationMatrixes: true,
        outputFaceBlendshapes: true,
      });
      if (cancelled) {
        landmarker.close();
        return;
      }
      instanceRef.current = landmarker;
      setFaceLandmarker(landmarker);
    }

    initFaceLandmarker().catch((e) => console.error("FaceLandmarker init failed", e));

    return () => {
      cancelled = true;
      instanceRef.current?.close();
      instanceRef.current = null;
      setFaceLandmarker(null);
    };
  }, []);

  return { faceLandmarker };
}
