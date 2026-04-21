import { Detection } from "@mediapipe/tasks-vision";

/**
 * Map intrinsic video pixels to CSS pixels in `layoutEl` for the same geometry
 * as object-fit: cover on the video (layout box = overlay parent, usually liveView).
 */
function intrinsicRectToLayout(
  video: HTMLVideoElement,
  layoutEl: HTMLElement,
  originX: number,
  originY: number,
  width: number,
  height: number
) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const ow = layoutEl.clientWidth;
  const oh = layoutEl.clientHeight;
  if (!vw || !vh || !ow || !oh) {
    return { left: 0, top: 0, width: 0, height: 0, scale: 1, insetX: 0, insetY: 0 };
  }
  const scale = Math.max(ow / vw, oh / vh);
  const insetX = (ow - vw * scale) / 2;
  const insetY = (oh - vh * scale) / 2;
  return {
    left: originX * scale + insetX,
    top: originY * scale + insetY,
    width: width * scale,
    height: height * scale,
    scale,
    insetX,
    insetY,
  };
}

function normalizedKeypointToLayout(
  video: HTMLVideoElement,
  layoutEl: HTMLElement,
  nx: number,
  ny: number
) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  return intrinsicRectToLayout(video, layoutEl, nx * vw, ny * vh, 0, 0);
}

export function displayVideoDetections(
  detections: Detection[],
  liveView: HTMLElement,
  children: HTMLElement[],
  video: HTMLVideoElement,
  /** When true, mirror overlay X to match a CSS `scaleX(-1)` preview (user-facing camera). */
  mirrorOverlayX = false
) {
  for (let child of children) {
    liveView.removeChild(child);
  }
  children.splice(0);

  const ow = liveView.clientWidth;

  for (let detection of detections) {
    let box = intrinsicRectToLayout(
      video,
      liveView,
      detection.boundingBox.originX,
      detection.boundingBox.originY,
      detection.boundingBox.width,
      detection.boundingBox.height
    );
    if (mirrorOverlayX && ow > 0) {
      box = { ...box, left: ow - box.left - box.width };
    }
    const labelWidth = Math.max(box.width - 10, 0);

    const p = document.createElement("p");
    p.innerText =
      "Confidence: " +
      Math.round(parseFloat(detection.categories[0].score + "") * 100) +
      "% .";
    p.setAttribute("class", "face-detection-info");
    p.style =
      "position:absolute;" +
      "left: " +
      box.left +
      "px;" +
      "top: " +
      (box.top - 30) +
      "px; " +
      "width: " +
      labelWidth +
      "px;";

    const highlighter = document.createElement("div");
    highlighter.setAttribute("class", "highlighter");
    highlighter.style =
      "position:absolute;" +
      "left: " +
      box.left +
      "px;" +
      "top: " +
      box.top +
      "px;" +
      "width: " +
      Math.max(box.width - 10, 0) +
      "px;" +
      "height: " +
      box.height +
      "px;";

    liveView.appendChild(highlighter);
    liveView.appendChild(p);

    children.push(highlighter);
    children.push(p);
    for (let keypoint of detection.keypoints) {
      let pt = normalizedKeypointToLayout(video, liveView, keypoint.x, keypoint.y);
      if (mirrorOverlayX && ow > 0) {
        pt = { ...pt, left: ow - pt.left };
      }
      const keypointEl = document.createElement("span");
      keypointEl.className = "key-point";
      keypointEl.style.position = "absolute";
      keypointEl.style.top = `${pt.top - 3}px`;
      keypointEl.style.left = `${pt.left - 3}px`;
      liveView.appendChild(keypointEl);
      children.push(keypointEl);
    }
  }
}
