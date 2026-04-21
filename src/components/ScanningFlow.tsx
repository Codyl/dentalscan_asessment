"use client";

import React, { useState, useRef, useCallback, useEffect } from "react";
import { Camera, CheckCircle2 } from "lucide-react";
import { DrawingUtils, FaceLandmarker } from "@mediapipe/tasks-vision";
import type { FaceLandmarkerResult, NormalizedLandmark } from "@mediapipe/tasks-vision";
import useFaceLandmarker from "@/app/hooks/useFaceLandmarker";

/**
 * CHALLENGE: SCAN ENHANCEMENT
 *
 * Your goal is to improve the User Experience of the Scanning Flow.
 * 1. Implement a Visual Guidance Overlay (e.g., a circle or mouth outline) on the video feed.
 * 2. Add real-time feedback to the user (e.g., "Face not centered", "Move closer").
 * 3. Ensure the UI feels premium and responsive.
 */

export default function ScanningFlow() {


  const [camReady, setCamReady] = useState(false);
  const [capturedImages, setCapturedImages] = useState<string[]>([]);
  const [currentStep, setCurrentStep] = useState(0);
  const [message, setMessage] = useState<string | null>(null);

  const { faceLandmarker } = useFaceLandmarker();

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const lastVideoTimeRef = useRef(-1);
  const rafRef = useRef(0);
  const latestResultsRef = useRef<FaceLandmarkerResult | null>(null);
  const drawingUtilsRef = useRef<DrawingUtils | null>(null);

  useEffect(() => {
    if (!faceLandmarker || !camReady || currentStep >= 5) return;

    const video = videoRef.current;
    if (!video) return;

    let cancelled = false;

    function calculateDistance(landmarks: NormalizedLandmark[]) {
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

    function predictWebcam() {
      if (cancelled) return;

      const canvas = canvasRef.current;
      if (!video || !canvas) {
        rafRef.current = requestAnimationFrame(predictWebcam);
        return;
      }

      if (
        video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
        video.videoWidth === 0 ||
        video.videoHeight === 0
      ) {
        rafRef.current = requestAnimationFrame(predictWebcam);
        return;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) {
        rafRef.current = requestAnimationFrame(predictWebcam);
        return;
      }

      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        drawingUtilsRef.current = null;
      }

      const startTimeMs = performance.now();
      if (video.currentTime !== lastVideoTimeRef.current) {
        lastVideoTimeRef.current = video.currentTime;
        latestResultsRef.current = faceLandmarker.detectForVideo(video, startTimeMs);

        const landmarks = latestResultsRef.current?.faceLandmarks[0];
        const upperLip = landmarks?.[13];
        const lowerLip = landmarks?.[14];

        const mouthOpenness = Math.abs(upperLip?.y - lowerLip?.y);
        const noseTip = landmarks?.[1];
        const distance = calculateDistance(landmarks);

        if (!upperLip || !lowerLip || !noseTip) {
          setMessage("Please ensure your face is visible in the camera.");
        }
        if (distance < 0.3) {
          setMessage("Please move closer to the camera.");
        }
        else if (distance > 0.4) {
          setMessage("Please move away from the camera.");
        }
        else if (noseTip?.y > 0.1 || noseTip?.x < 0.3 || noseTip?.x > 0.7) {
          setMessage("Please adjust your head position.");
          console.log(noseTip?.y, noseTip?.x);
        }
        else if (mouthOpenness < 0.05) { // Threshold depends on your needs
          setMessage("Please open your mouth wider or use retractors.");
        }
        else {
          setMessage('Ready to capture image');
        }

      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const drawingUtils =
        drawingUtilsRef.current ?? (drawingUtilsRef.current = new DrawingUtils(ctx));

      const results = latestResultsRef.current;
      if (results?.faceLandmarks) {
        for (const landmarks of results.faceLandmarks) {
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_TESSELATION, {
          //     color: "#C0C0C070",
          //     lineWidth: 1,
          //   });
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, {
          //     color: "#FF3030",
          //   });
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, {
          //     color: "#FF3030",
          //   });
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, {
          //     color: "#30FF30",
          //   });
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, {
          //     color: "#30FF30",
          //   });
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, {
          //     color: "#E0E0E0",
          //   });
          drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LIPS, {
            color: "#E0E0E0",
          });
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS, {
          //     color: "#FF3030",
          //   });
          //   drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS, {
          //     color: "#30FF30",
          //   });
        }
      }

      rafRef.current = requestAnimationFrame(predictWebcam);
    }

    function startLoop() {
      if (cancelled) return;
      rafRef.current = requestAnimationFrame(predictWebcam);
    }

    if (
      video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
      video.videoWidth > 0 &&
      video.videoHeight > 0
    ) {
      startLoop();
    } else {
      video.addEventListener("loadeddata", startLoop, { once: true });
    }

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
      video.removeEventListener("loadeddata", startLoop);
      lastVideoTimeRef.current = -1;
      latestResultsRef.current = null;
      drawingUtilsRef.current = null;
      const c = canvasRef.current;
      const cx = c?.getContext("2d");
      if (c && cx) {
        cx.clearRect(0, 0, c.width, c.height);
      }
    };
  }, [faceLandmarker, camReady, currentStep]);

  const VIEWS = [
    { label: "Front View", instruction: "Smile and look straight at the camera." },
    { label: "Left View", instruction: "Turn your head to the left." },
    { label: "Right View", instruction: "Turn your head to the right." },
    { label: "Upper Teeth", instruction: "Tilt your head back and open wide." },
    { label: "Lower Teeth", instruction: "Tilt your head down and open wide." },
  ];

  // Initialize Camera
  useEffect(() => {
    async function startCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" } });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          setCamReady(true);
        }
      } catch (err) {
        console.error("Camera access denied", err);
      }
    }
    startCamera();
  }, []);

  const handleCapture = useCallback(() => {
    // Boilerplate logic for capturing a frame from the video feed
    const video = videoRef.current;
    if (!video) return;

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.drawImage(video, 0, 0);
      const dataUrl = canvas.toDataURL("image/jpeg");
      setCapturedImages((prev) => [...prev, dataUrl]);
      setCurrentStep((prev) => prev + 1);
    }
  }, []);

  return (
    <div className="flex flex-col items-center bg-black min-h-screen text-white">
      {/* Header */}
      <div className="p-4 w-full bg-zinc-900 border-b border-zinc-800 flex justify-between">
        <h1 className="font-bold text-blue-400">DentalScan AI</h1>
        <span className="text-xs text-zinc-500">Step {currentStep + 1}/5</span>
      </div>

      {/* Main Viewport */}
      <div className="relative aspect-[3/4] w-full max-w-md overflow-hidden bg-zinc-950">
        {currentStep < 5 ? (
          <>
            <div className="absolute inset-0 z-[12] scale-x-100">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="absolute inset-0 z-0 h-full w-full object-cover grayscale opacity-80"
              />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 z-[13] h-full w-full object-cover"
                aria-hidden
              />
              {/* TODO: Implement the Guidance Overlay here */}
              <div className="pointer-events-none absolute inset-0 z-[11] flex items-center justify-center border-2 border-dashed border-zinc-700">
                <span className="aspect-square w-3/4 rounded-full border-2 border-dashed border-zinc-700" />
                <div className="absolute top-full left-1/2 -translate-x-1/2 -translate-y-[200%] flex items-center justify-center">
                  {message && <div className="bg-white text-black p-2 rounded-md"><p className="text-sm">{message}</p></div>}
                </div>
              </div>
            </div>

            {/* Instruction Overlay */}
            <div className="pointer-events-none absolute bottom-0 left-0 right-0 z-20 bg-gradient-to-t from-black to-transparent p-6 text-center">
              <p className="text-sm font-medium">{VIEWS[currentStep].instruction}</p>
            </div>
          </>
        ) : (
          <div className="text-center p-10">
            <CheckCircle2 size={48} className="text-green-500 mx-auto mb-4" />
            <h2 className="text-xl font-bold">Scan Complete</h2>
            <p className="text-zinc-400 mt-2">Uploading results...</p>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="p-10 w-full flex justify-center">
        {currentStep < 5 && (
          <button
            onClick={handleCapture}
            className="w-20 h-20 rounded-full border-4 border-white flex items-center justify-center active:scale-90 transition-transform"
          >
            <div className="w-16 h-16 rounded-full bg-white flex items-center justify-center">
              <Camera className="text-black" />
            </div>
          </button>
        )}
      </div>

      {/* Thumbnails */}
      <div className="flex gap-2 p-4 overflow-x-auto w-full">
        {VIEWS.map((v, i) => (
          <div
            key={i}
            className={`w-16 h-20 rounded border-2 shrink-0 ${i === currentStep ? "border-blue-500 bg-blue-500/10" : "border-zinc-800"}`}
          >
            {capturedImages[i] ? (
              <img src={capturedImages[i]} className="w-full h-full object-cover" />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-[10px] text-zinc-700">{i + 1}</div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
