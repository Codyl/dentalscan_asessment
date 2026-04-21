"use client";

import React, { useState, useRef, useCallback, useEffect } from "react";
import { Camera, CheckCircle2 } from "lucide-react";
import { DrawingUtils, FaceLandmarker } from "@mediapipe/tasks-vision";
import type { FaceLandmarkerResult, NormalizedLandmark } from "@mediapipe/tasks-vision";
import useFaceLandmarker from "@/app/hooks/useFaceLandmarker";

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

type ThreadMessage = {
  id: string;
  content: string;
  sender: string;
  createdAt: string;
};

function clampToBounds(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function analyzeTeethVisibility(
  video: HTMLVideoElement,
  landmarks: NormalizedLandmark[],
  workCanvas: HTMLCanvasElement
): TeethDetectionMetrics | null {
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
  const [scanId, setScanId] = useState<string | null>(null);
  const [scanSubmitted, setScanSubmitted] = useState(false);
  const [scanSubmissionError, setScanSubmissionError] = useState<string | null>(null);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [threadMessages, setThreadMessages] = useState<ThreadMessage[]>([]);
  const [draftMessage, setDraftMessage] = useState("");
  const [isSendingMessage, setIsSendingMessage] = useState(false);
  const [messagingError, setMessagingError] = useState<string | null>(null);

  const { faceLandmarker } = useFaceLandmarker();

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const lastVideoTimeRef = useRef(-1);
  const rafRef = useRef(0);
  const latestResultsRef = useRef<FaceLandmarkerResult | null>(null);
  const drawingUtilsRef = useRef<DrawingUtils | null>(null);
  const offscreenCanvasRef = useRef<HTMLCanvasElement | null>(null);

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

        if (!upperLip || !lowerLip || !noseTip || !landmarks) {
          setMessage("Please ensure your face is visible in the camera.");
        }
        if (distance < 0.3) {
          setMessage("Please move closer to the camera.");
        }
        else if (distance > 0.4) {
          setMessage("Please move away from the camera.");
        }
        else if (noseTip?.y > 0.3 || noseTip?.x < 0.3 || noseTip?.x > 0.7) {
          setMessage("Please adjust your head position.");
          console.log(noseTip?.y, noseTip?.x);
        }
        else if (mouthOpenness < 0.05) {
          setMessage("Please open your mouth wider or use retractors.");
        }
        else {
          const offscreen =
            offscreenCanvasRef.current ?? (offscreenCanvasRef.current = document.createElement("canvas"));
          const teethAnalysis = analyzeTeethVisibility(video, landmarks, offscreen);
          if (!teethAnalysis) {
            setMessage("Mouth region not clear yet. Hold still and try again.");
          } else if (!teethAnalysis.teethVisible) {
            if (teethAnalysis.meanLuma < 72) {
              setMessage("Too dark inside the mouth. Please improve lighting.");
            } else {
              setMessage("Teeth not clearly visible. Open wider and hold steady.");
            }
          } else {
            setMessage("Ready to capture image");
          }
        }

      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);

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

  useEffect(() => {
    if (currentStep < 5 || scanSubmitted) return;

    let cancelled = false;
    const submitScan = async () => {
      setScanSubmissionError(null);
      const nextScanId = `scan-${Date.now()}`;
      try {
        const scanResponse = await fetch("/api/notify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scanId: nextScanId,
            status: "completed",
            clinicId: "clinic-demo",
            images: capturedImages,
          }),
        });

        if (!scanResponse.ok) {
          throw new Error("Failed to submit scan notification.");
        }

        const scanPayload = (await scanResponse.json()) as {
          scan?: { id?: string };
          notification?: { message?: string };
        };

        if (!cancelled) {
          setScanSubmitted(true);
          setScanId(scanPayload.scan?.id ?? nextScanId);
          setMessage(scanPayload.notification?.message ?? "Scan uploaded and clinic notified.");
        }
      } catch (error) {
        if (!cancelled) {
          setScanSubmissionError("Could not complete upload. Please retry.");
          console.error(error);
        }
      }
    };

    void submitScan();

    return () => {
      cancelled = true;
    };
  }, [capturedImages, currentStep, scanSubmitted]);

  const sendMessage = useCallback(async () => {
    const normalizedContent = draftMessage.trim();
    if (!normalizedContent) return;

    setIsSendingMessage(true);
    setMessagingError(null);

    try {
      const response = await fetch("/api/messaging", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          threadId,
          content: normalizedContent,
          sender: "patient",
          patientId: "patient-demo",
        }),
      });

      if (!response.ok) {
        throw new Error("Could not send message.");
      }

      const payload = (await response.json()) as {
        threadId: string;
        message: ThreadMessage;
      };

      setThreadId(payload.threadId);
      setThreadMessages((prev) => [...prev, payload.message]);
      setDraftMessage("");
    } catch (error) {
      setMessagingError("Message failed to send. Try again.");
      console.error(error);
    } finally {
      setIsSendingMessage(false);
    }
  }, [draftMessage, threadId]);

  useEffect(() => {
    if (!threadId) return;

    let cancelled = false;
    const loadThreadMessages = async () => {
      try {
        const response = await fetch(`/api/messaging?threadId=${threadId}`);
        if (!response.ok) return;
        const payload = (await response.json()) as { messages?: ThreadMessage[] };
        if (!cancelled && payload.messages) {
          setThreadMessages(payload.messages);
        }
      } catch (error) {
        console.error(error);
      }
    };

    void loadThreadMessages();

    return () => {
      cancelled = true;
    };
  }, [threadId]);

  return (
    <div className="flex flex-col items-center bg-black min-h-screen text-white">
      {/* Header */}
      <div className="p-4 w-full bg-zinc-900 border-b border-zinc-800 flex justify-between">
        <h1 className="font-bold text-blue-400">DentalScan AI</h1>
        <span className="text-xs text-zinc-500">
          {currentStep < 5 ? `Step ${currentStep + 1}/5` : "Scan Result"}
        </span>
      </div>

      {/* Main Viewport */}
      <div className="relative w-full max-w-5xl overflow-hidden bg-zinc-950">
        {currentStep < 5 ? (
          <div className="relative mx-auto aspect-[3/4] w-full max-w-md">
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
          </div>
        ) : (
          <div className="grid gap-4 p-6 md:grid-cols-[2fr_1fr]">
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-6">
              <CheckCircle2 size={48} className="text-green-500 mb-4" />
              <h2 className="text-xl font-bold">Scan Complete</h2>
              <p className="text-zinc-400 mt-2">
                {scanSubmitted ? "Clinic has been alerted to join telehealth." : "Uploading results..."}
              </p>
              {scanSubmissionError && <p className="mt-3 text-sm text-red-400">{scanSubmissionError}</p>}
              {scanId && <p className="mt-3 text-xs text-zinc-500">Reference: {scanId}</p>}
              <div className="mt-4 grid grid-cols-5 gap-2">
                {capturedImages.map((image, idx) => (
                  <img
                    key={`${image}-${idx}`}
                    src={image}
                    alt={`Captured view ${idx + 1}`}
                    className="h-20 w-full rounded border border-zinc-700 object-cover"
                  />
                ))}
              </div>
            </div>

            <aside className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
              <h3 className="text-sm font-semibold text-blue-300">Quick Message to Clinic</h3>
              <p className="mt-1 text-xs text-zinc-400">Share symptoms, urgency, or preferred callback details.</p>

              <div className="mt-4 h-56 space-y-2 overflow-y-auto rounded border border-zinc-800 bg-black/30 p-3">
                {threadMessages.length === 0 ? (
                  <p className="text-xs text-zinc-500">No messages yet.</p>
                ) : (
                  threadMessages.map((item) => (
                    <div
                      key={item.id}
                      className={`rounded-md px-3 py-2 text-sm ${
                        item.sender === "patient" ? "bg-blue-500/20 text-blue-100" : "bg-zinc-800 text-zinc-200"
                      }`}
                    >
                      {item.content}
                    </div>
                  ))
                )}
              </div>

              <textarea
                value={draftMessage}
                onChange={(event) => setDraftMessage(event.target.value)}
                className="mt-3 h-20 w-full resize-none rounded-md border border-zinc-700 bg-black/30 p-2 text-sm outline-none focus:border-blue-500"
                placeholder="Type a quick message..."
              />
              {messagingError && <p className="mt-2 text-xs text-red-400">{messagingError}</p>}
              <button
                onClick={() => void sendMessage()}
                disabled={isSendingMessage || !draftMessage.trim()}
                className="mt-3 w-full rounded-md bg-blue-600 px-3 py-2 text-sm font-medium disabled:cursor-not-allowed disabled:bg-zinc-700"
              >
                {isSendingMessage ? "Sending..." : "Send to Clinic"}
              </button>
            </aside>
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
      {currentStep < 5 && (
        <div className="flex gap-2 p-4 overflow-x-auto w-full">
          {VIEWS.map((v, i) => (
            <div
              key={i}
              className={`w-16 h-20 rounded border-2 shrink-0 ${i === currentStep ? "border-blue-500 bg-blue-500/10" : "border-zinc-800"}`}
            >
              {capturedImages[i] ? (
                <img src={capturedImages[i]} className="w-full h-full object-cover" alt={`${v.label} capture`} />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-[10px] text-zinc-700">{i + 1}</div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
