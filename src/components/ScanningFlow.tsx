"use client";

import React, { useState, useRef, useCallback, useEffect } from "react";
import { Camera, CheckCircle2 } from "lucide-react";
import useFaceDetector from "@/app/hooks/useFaceDetector";
import { displayVideoDetections } from "@/utils/helpers/displayVideoDetections";

/**
 * CHALLENGE: SCAN ENHANCEMENT
 * 
 * Your goal is to improve the User Experience of the Scanning Flow.
 * 1. Implement a Visual Guidance Overlay (e.g., a circle or mouth outline) on the video feed.
 * 2. Add real-time feedback to the user (e.g., "Face not centered", "Move closer").
 * 3. Ensure the UI feels premium and responsive.
 */

export default function ScanningFlow() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayChildrenRef = useRef<HTMLElement[]>([]);
  /** Sibling of video inside the mirrored wrapper — detection overlays append here (same transform as video). */
  const overlayLayerRef = useRef<HTMLDivElement>(null);
  const [camReady, setCamReady] = useState(false);
  const [capturedImages, setCapturedImages] = useState<string[]>([]);
  const [currentStep, setCurrentStep] = useState(0);
  const { faceDetector } = useFaceDetector();

  const lastVideoTimeRef = useRef(-1);
  const rafRef = useRef(0);

  useEffect(() => {
    if (!faceDetector || !camReady || currentStep >= 5) return;

    const video = videoRef.current;
    const overlayLayer = overlayLayerRef.current;
    if (!video || !overlayLayer) return;

    let cancelled = false;

    function predictWebcam() {
      if (cancelled) return;

      const v = videoRef.current;
      const layer = overlayLayerRef.current;
      if (!v || !layer) {
        rafRef.current = requestAnimationFrame(predictWebcam);
        return;
      }

      if (
        v.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
        v.videoWidth === 0 ||
        v.videoHeight === 0
      ) {
        rafRef.current = requestAnimationFrame(predictWebcam);
        return;
      }

      const startTimeMs = performance.now();
      if (v.currentTime !== lastVideoTimeRef.current) {
        lastVideoTimeRef.current = v.currentTime;
        const detections = faceDetector.detectForVideo(v, startTimeMs).detections;
        displayVideoDetections(detections, layer, overlayChildrenRef.current, v);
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
      const layer = overlayLayerRef.current;
      for (const el of overlayChildrenRef.current) {
        if (layer && el.parentNode === layer) {
          layer.removeChild(el);
        }
      }
      overlayChildrenRef.current.length = 0;
      lastVideoTimeRef.current = -1;
    };
  }, [faceDetector, camReady, currentStep]);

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
            <div className="absolute inset-0 z-[12] -scale-x-100">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="absolute inset-0 z-0 h-full w-full object-cover grayscale opacity-80"
              />
              {/* TODO: Implement the Guidance Overlay here */}
              <div className="pointer-events-none absolute inset-0 z-[11] flex items-center justify-center border-2 border-dashed border-zinc-700">
                <span className="aspect-square w-full rounded-full border-2 border-dashed border-zinc-700" />
              </div>
              <div
                ref={overlayLayerRef}
                className="pointer-events-none absolute inset-0 z-[15]"
                aria-hidden
              />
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
            className={`w-16 h-20 rounded border-2 shrink-0 ${i === currentStep ? 'border-blue-500 bg-blue-500/10' : 'border-zinc-800'}`}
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
