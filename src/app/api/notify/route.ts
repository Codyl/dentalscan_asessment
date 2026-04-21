import { NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";

/**
 * CHALLENGE: NOTIFICATION SYSTEM
 * 
 * Your goal is to implement a robust notification logic.
 * 1. When a scan is "completed", create a record in the Notification table.
 * 2. Return a success status to the client.
 * 3. Bonus: Handle potential errors (e.g., database connection issues).
 */

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const { scanId, status, clinicId, images } = body as {
      scanId?: string;
      status?: string;
      clinicId?: string;
      images?: string[];
    };

    if (!scanId || !status) {
      return NextResponse.json({ error: "scanId and status are required." }, { status: 400 });
    }

    if (status === "completed") {
      const savedScan = await prisma.scan.upsert({
        where: { id: scanId },
        update: {
          status,
          images: Array.isArray(images) ? images.join(",") : "",
        },
        create: {
          id: scanId,
          status,
          images: Array.isArray(images) ? images.join(",") : "",
        },
      });

      const notification = await prisma.notification.create({
        data: {
          userId: clinicId ?? "clinic-demo",
          title: "Scan Completed",
          message: `Patient scan ${savedScan.id} is complete and ready for telehealth follow-up.`,
          read: false,
        },
      });

      return NextResponse.json({
        ok: true,
        message: "Notification stored",
        scan: savedScan,
        notification,
      });
    }

    return NextResponse.json({ ok: true });
  } catch (err) {
    console.error("Notification API Error:", err);
    return NextResponse.json({ error: "Internal Server Error" }, { status: 500 });
  }
}
