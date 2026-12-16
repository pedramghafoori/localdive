// Raw BGRA and one JSON header per frame, sent only through the parent's pipe.
import Foundation
import ScreenCaptureKit
import CoreGraphics
import CoreText
import CoreMedia
import CoreVideo
import Darwin

func now() -> Double { ProcessInfo.processInfo.systemUptime }
func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

struct Header: Encodable {
    let width, height, stride: Int
    let time: Double
    let scale: Double
    let x, y: Int
    var logicalWidth: Double?
    var logicalHeight: Double?
}

func emit(_ h: Header, _ data: Data) {
    do {
        let out = FileHandle.standardOutput
        try out.write(contentsOf: JSONEncoder().encode(h) + Data([10]))
        try out.write(contentsOf: data)
    } catch { exit(0) } // The reader closed its end.
}

final class Feed: NSObject, SCStreamOutput, SCStreamDelegate {
    let display: SCDisplay
    init(_ display: SCDisplay) { self.display = display }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fail("ScreenCaptureKit stopped: \(error.localizedDescription)")
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .screen, sample.isValid,
              let info = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
                  as? [[SCStreamFrameInfo: Any]])?.first,
              let status = info[.status] as? Int,
              status == SCFrameStatus.complete.rawValue,
              let pixels = sample.imageBuffer else { return }
        let timestamp = sample.presentationTimeStamp.seconds
        guard CGDisplayBounds(display.displayID) == display.frame
            else { fail("Display changed. Restart the feed.") }
        guard CVPixelBufferLockBaseAddress(pixels, .readOnly) == kCVReturnSuccess else { return }
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixels) else { return }
        let w = CVPixelBufferGetWidth(pixels), h = CVPixelBufferGetHeight(pixels)
        let stride = CVPixelBufferGetBytesPerRow(pixels)
        let scale = Double(w) / display.frame.width
        emit(Header(width: w, height: h, stride: stride, time: timestamp,
                    scale: scale, x: Int(display.frame.minX), y: Int(display.frame.minY),
                    logicalWidth: display.frame.width, logicalHeight: display.frame.height),
             Data(bytesNoCopy: base, count: stride * h, deallocator: .none))
    }
}

// Five seconds at 30 Hz. Idle, dialog, progress, a short notification, then idle.
// No frame labels are included in the protocol.
func replay(_ count: Int, paced: Bool) {
    let w = 1280, h = 800
    let context = CGContext(data:nil, width:w, height:h, bitsPerComponent:8, bytesPerRow:w*4,
        space:CGColorSpaceCreateDeviceRGB(), bitmapInfo:CGBitmapInfo.byteOrder32Little.rawValue |
            CGImageAlphaInfo.premultipliedFirst.rawValue)!
    func rect(_ x:Int, _ y:Int, _ width:Int, _ height:Int, _ gray:CGFloat) {
        context.setFillColor(gray:gray, alpha:1)
        context.fill(CGRect(x:x, y:y, width:width, height:height))
    }
    func label(_ text:String, _ x:Int, _ y:Int) {
        let font = CTFontCreateWithName("Helvetica" as CFString, 32, nil)
        let str = NSAttributedString(string:text, attributes:[NSAttributedString.Key(kCTFontAttributeName as String):font])
        context.textPosition = CGPoint(x:x, y:y)
        CTLineDraw(CTLineCreateWithAttributedString(str), context)
    }
    let start = now()
    for i in 0..<count {
        autoreleasepool {
            let n = i % 150
            if paced { Thread.sleep(forTimeInterval:max(0,start+Double(i)/30-now())) }
            rect(0,0,w,h,0.94)
            label("Documents",48,720)
            for row in 0..<9 { rect(48,640-row*64,880,32,0.81) }
            if (30..<90).contains(n) {
                rect(320,260,640,280,1)
                label("Loading records",392,440)
                rect(392,344,480,28,0.8)
                rect(392,344,8*(n-29),28,0.17)
            }
            if (90..<96).contains(n) {
                rect(884,660,360,90,1)
                label("Records saved",908,692)
            }
            emit(Header(width:w,height:h,stride:w*4,time:now(),scale:1,x:0,y:0),
                 Data(bytesNoCopy:context.data!,count:w*h*4,deallocator:.none))
        }
    }
}

@main struct Main {
    static func main() async throws {
        let args = CommandLine.arguments
        if args.contains("--probe") {
            print("screen_permission=\(CGPreflightScreenCaptureAccess()) display=\(CGMainDisplayID())")
            return
        }
        if args.contains("--replay") {
            replay(Int(args.last!) ?? 150, paced:args.contains("--paced"))
            return
        }
        if args.contains("--displays") {
            var count: UInt32 = 0
            guard CGGetActiveDisplayList(0,nil,&count) == .success, count > 0
                else { fail("No active display") }
            var ids = [CGDirectDisplayID](repeating:0,count:Int(count))
            guard CGGetActiveDisplayList(count,&ids,&count) == .success
                else { fail("Cannot list displays") }
            print(ids.prefix(Int(count)).map(String.init).joined(separator:" "))
            return
        }
        guard args.count >= 2, args[1] == "--live" else { fail("Choose --live [ID], --displays, --probe or --replay [--paced] COUNT") }
        guard let id = args.count == 2 ? CGMainDisplayID() : UInt32(args[2])
            else { fail("Invalid display ID") }
        guard CGPreflightScreenCaptureAccess() || CGRequestScreenCaptureAccess() else {
            fail("Allow Screen Recording for the launching app, restart it and try again.")
        }
        let sources = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly:true)
        guard let display = sources.displays.first(where: { $0.displayID == id })
            else { fail("Display unavailable") }
        let assistant = sources.applications.filter { $0.bundleIdentifier == "org.localdive.vision" || $0.processID == getppid() }
        let filter = SCContentFilter(display:display, excludingApplications:assistant, exceptingWindows:[])
        let config = SCStreamConfiguration()
        let ratio = min(1.0, 1600.0 / max(display.frame.width, display.frame.height))
        config.width = Int((display.frame.width * ratio).rounded())
        config.height = Int((display.frame.height * ratio).rounded())
        config.showsCursor = false
        config.capturesAudio = false
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.minimumFrameInterval = CMTime(value:1,timescale:30)
        config.queueDepth = 3
        let delegate = Feed(display)
        let stream = SCStream(filter:filter, configuration:config, delegate:delegate)
        try stream.addStreamOutput(delegate,type:.screen,sampleHandlerQueue:DispatchQueue(label:"vision.frames"))
        try await stream.startCapture()
        // Keep both objects alive. No persistent capture daemon.
        while getppid() != 1 {
            try await Task.sleep(nanoseconds:500_000_000)
            withExtendedLifetime((stream,delegate)) {}
        }
        try await stream.stopCapture()
    }
}
