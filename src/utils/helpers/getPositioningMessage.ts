import type { MutableRefObject } from "react";
import type { FaceLandmarkerResult, NormalizedLandmark } from "@mediapipe/tasks-vision";

const INNER_MOUTH_INDICES = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
];

type TeethDetectionMetrics = {
  meanLuma: number;
  brightRatio: number;
  edgeRatio: number;
  validPixelCount: number;
  teethVisible: boolean;
};

const clampToBounds = (value: number, min: number, max: number) => {
  return Math.max(min, Math.min(max, value));
}

const analyzeTeethVisibility = (
  video: HTMLVideoElement,
  landmarks: NormalizedLandmark[],
  workCanvas: HTMLCanvasElement
): TeethDetectionMetrics | null => {
  const mouthPoints = INNER_MOUTH_INDICES.map((idx) => landmarks[idx]).filter(
    (point): point is NormalizedLandmark => Boolean(point)
  );
  if (mouthPoints.length < 8 || video.videoWidth === 0 || video.videoHeight === 0) return null;

  const pointsPx = mouthPoints.map((point) => ({
    x: point.x * video.videoWidth,
    y: point.y * video.videoHeight,
  }));

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;

  for (const point of pointsPx) {
    minX = Math.min(minX, point.x);
    minY = Math.min(minY, point.y);
    maxX = Math.max(maxX, point.x);
    maxY = Math.max(maxY, point.y);
  }

  const width = Math.max(maxX - minX, 1);
  const height = Math.max(maxY - minY, 1);
  const padX = width * 0.12;
  const padY = height * 0.2;

  const sx = clampToBounds(Math.floor(minX - padX), 0, video.videoWidth - 1);
  const sy = clampToBounds(Math.floor(minY - padY), 0, video.videoHeight - 1);
  const ex = clampToBounds(Math.ceil(maxX + padX), sx + 1, video.videoWidth);
  const ey = clampToBounds(Math.ceil(maxY + padY), sy + 1, video.videoHeight);
  const sw = Math.max(ex - sx, 1);
  const sh = Math.max(ey - sy, 1);

  workCanvas.width = sw;
  workCanvas.height = sh;
  const ctx = workCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;

  ctx.clearRect(0, 0, sw, sh);
  ctx.globalCompositeOperation = "source-over";
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);

  // Keep only the polygon interior so lips/skin around mouth don't bias metrics.
  ctx.globalCompositeOperation = "destination-in";
  ctx.beginPath();
  pointsPx.forEach((point, index) => {
    const x = point.x - sx;
    const y = point.y - sy;
    if (index === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.closePath();
  ctx.fill();
  ctx.globalCompositeOperation = "source-over";

  const imageData = ctx.getImageData(0, 0, sw, sh);
  const { data } = imageData;
  const totalPixels = sw * sh;
  const gray = new Float32Array(totalPixels);
  const validMask = new Uint8Array(totalPixels);

  let validPixelCount = 0;
  let brightPixelCount = 0;
  let lumaSum = 0;

  for (let i = 0; i < totalPixels; i += 1) {
    const idx = i * 4;
    const alpha = data[idx + 3];
    if (alpha < 20) continue;

    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    validMask[i] = 1;
    gray[i] = luma;
    validPixelCount += 1;
    lumaSum += luma;

    if (luma > 145) {
      brightPixelCount += 1;
    }
  }

  if (validPixelCount < 120) return null;

  let edgeCount = 0;
  for (let y = 1; y < sh - 1; y += 1) {
    for (let x = 1; x < sw - 1; x += 1) {
      const center = y * sw + x;
      if (!validMask[center]) continue;

      const left = center - 1;
      const right = center + 1;
      const up = center - sw;
      const down = center + sw;
      if (!validMask[left] || !validMask[right] || !validMask[up] || !validMask[down]) continue;

      const dx = gray[right] - gray[left];
      const dy = gray[down] - gray[up];
      const magnitude = Math.hypot(dx, dy);
      if (magnitude > 50) {
        edgeCount += 1;
      }
    }
  }

  const meanLuma = lumaSum / validPixelCount;
  const brightRatio = brightPixelCount / validPixelCount;
  const edgeRatio = edgeCount / validPixelCount;

  const tooDark = meanLuma < 72;
  const lowSignal = edgeRatio < 0.03 && brightRatio < 0.05;
  const teethVisible =
    !tooDark &&
    !lowSignal &&
    brightRatio > 0.08 &&
    edgeRatio > 0.06 &&
    meanLuma > 85;

  return {
    meanLuma,
    brightRatio,
    edgeRatio,
    validPixelCount,
    teethVisible,
  };
}

const calculateDistance = (landmarks: NormalizedLandmark[] | undefined) => {
      const leftEye = landmarks?.[468];
      const rightEye = landmarks?.[473];
      if (!leftEye || !rightEye) return 0;

      // Calculate Euclidean Distance in normalized coordinates (0.0 to 1.0)
      const distance = Math.sqrt(
        Math.pow(rightEye.x - leftEye.x, 2) +
        Math.pow(rightEye.y - leftEye.y, 2) +
        Math.pow(rightEye.z - leftEye.z, 2)
      );

      return distance;
}

const getPositioningMessage = (
  latestResultsRef: MutableRefObject<FaceLandmarkerResult | null>,
  video: HTMLVideoElement,
  offscreenCanvasRef: MutableRefObject<HTMLCanvasElement | null>,
  imageId: 'front' | 'left' | 'right' | 'top' | 'bottom'
) => {
  const landmarks = latestResultsRef.current?.faceLandmarks[0];
  const upperLip = landmarks?.[13];
  const lowerLip = landmarks?.[14];
  const leftEye = landmarks?.[468];
  const rightEye = landmarks?.[473];

  const mouthOpenness = Math.abs(upperLip?.y - lowerLip?.y);
  const noseTip = landmarks?.[1];
  const distance = calculateDistance(landmarks);
  
  if (!upperLip || !lowerLip || !noseTip || !leftEye || !rightEye || !landmarks) {
    return "Please ensure your face is visible in the camera.";
  }
  if (distance < 0.3) {
    return "Please move closer to the camera.";
  }
  if (distance > 0.4) {
    return "Please move away from the camera.";
  }

  const eyeYDiff = leftEye.y - rightEye.y;
  const lipToNoseY = ((upperLip.y + lowerLip.y) / 2) - noseTip.y;
  const noseEyeCenterDeltaX = noseTip.x - ((leftEye.x + rightEye.x) / 2);
  const hasStrongEyeTilt = Math.abs(eyeYDiff) > 0.06;

  if (imageId === "front") {
    if (hasStrongEyeTilt || Math.abs(noseEyeCenterDeltaX) > 0.05) {
      return "Face straight toward the camera.";
    }
  } else if (imageId === "left") {
    if (noseEyeCenterDeltaX < 0.03 || hasStrongEyeTilt) {
      return "Turn more to your left.";
    }
  } else if (imageId === "right") {
    if (noseEyeCenterDeltaX > -0.03 || hasStrongEyeTilt) {
      return "Turn more to your right.";
    }
  } else if (imageId === "top") {
    if (lipToNoseY < 0.12 || hasStrongEyeTilt) {
      return "Tilt your head back more.";
    }
  } else if (imageId === "bottom") {
    if (lipToNoseY > 0.2 || hasStrongEyeTilt) {
      return "Tilt your head down more.";
    }
  }

  if (mouthOpenness < 0.05) {
    return "Please open your mouth wider or use retractors.";
  }

  const offscreen =
    offscreenCanvasRef.current ?? (offscreenCanvasRef.current = document.createElement("canvas"));
  const teethAnalysis = analyzeTeethVisibility(video, landmarks, offscreen);
  if (!teethAnalysis) {
    return "Mouth region not clear yet. Hold still and try again.";
  }
  if (!teethAnalysis.teethVisible) {
    if (teethAnalysis.meanLuma < 72) {
      return "Too dark inside the mouth. Please improve lighting.";
    }
    return "Teeth not clearly visible. Open wider and hold steady.";
  }

  return "Ready to capture image";
};

export default getPositioningMessage;