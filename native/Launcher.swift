import AppKit
import AVFoundation
import ApplicationServices

let root = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
let item = NSStatusBar.system.statusItem(withLength:NSStatusItem.variableLength)
let menu = NSMenu()
let state = NSMenuItem(title:"Ready", action:nil, keyEquivalent:"")
let details = NSMenuItem(title:"", action:nil, keyEquivalent:"")
let bubble = NSPanel(contentRect:NSRect(x:0,y:0,width:430,height:116),
    styleMask:[.nonactivatingPanel,.borderless], backing:.buffered, defer:false)
let label = NSTextField(wrappingLabelWithString:"")
var process: Process?
var generation = 0
var pending = false
var running = false

func status(_ message:String) {
    state.title = String(message.prefix(86))
    item.button?.toolTip = message
    details.title = String(message.dropFirst(86).prefix(95))
    details.isHidden = details.title.isEmpty
    if message.hasPrefix("Approve ") || message.hasPrefix("Error") || message.hasPrefix("Answer") {
        pending = message.hasPrefix("Approve ")
        label.stringValue = String(message.prefix(200))
        if let r = NSScreen.main?.visibleFrame {
            bubble.setFrameTopLeftPoint(NSPoint(x:r.maxX-450,y:r.maxY-18))
        }
        bubble.orderFrontRegardless()
        let stamp = generation
        DispatchQueue.main.asyncAfter(deadline:.now() + (pending ? 12 : 7)) {
            if generation == stamp && label.stringValue == String(message.prefix(200)) {
                bubble.orderOut(nil)
            }
        }
    } else if pending { pending = false; bubble.orderOut(nil) }
    item.button?.title = running ? (pending ? "◉ F8?" : "◉ Dive") : "○ Dive"
}

func stop() {
    generation += 1
    running = false
    if let p = process, p.isRunning { p.terminate() }
    process = nil
    bubble.orderOut(nil)
    status("Stopped • Start to listen")
}
func start() {
    stop()
    let stamp = generation
    status("Checking permissions…")
    if !CGPreflightScreenCaptureAccess() {
        _ = CGRequestScreenCaptureAccess()
        status("Error • Allow LocalDiveVision in Screen & System Audio Recording, then quit and reopen.")
        return
    }
    if !AXIsProcessTrusted() {
        let opts = ["AXTrustedCheckOptionPrompt":true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(opts)
        status("Error • Allow LocalDiveVision under Privacy & Security → Accessibility. Retry Start.")
        return
    }
    if !CGPreflightListenEventAccess() { _ = CGRequestListenEventAccess() }
    AVCaptureDevice.requestAccess(for:.audio) { granted in
        DispatchQueue.main.async {
            guard stamp == generation else {return}
            guard granted else {status("Error • Allow Microphone in Privacy & Security, then retry.");return}
            let p = Process(), output = Pipe()
            p.executableURL = root.appendingPathComponent(".venv/bin/python")
            p.arguments = ["-u","-m","localdive.vision"]
            p.currentDirectoryURL = root
            p.standardOutput = output
            p.standardError = FileHandle.nullDevice
            p.terminationHandler = { child in
                DispatchQueue.main.async {
                    if stamp == generation {
                        running = false
                        process = nil
                        if !state.title.hasPrefix("Error") {
                            status(child.terminationStatus == 0 ? "Stopped • Start to listen" : "Error • Start failed. Run ./dive doctor and retry.")
                        } else { item.button?.title = "○ Dive" }
                    }
                }
            }
            do {
                try p.run()
                process = p
                running = true
                status("Starting local models…")
                DispatchQueue.global().async {
                    var buffer = Data()
                    while true {
                        let data = output.fileHandleForReading.availableData
                        if data.isEmpty {break}
                        buffer.append(data)
                        while let end = buffer.firstIndex(of:10) {
                            let line = String(decoding:buffer[..<end],as:UTF8.self)
                            buffer.removeSubrange(...end)
                            DispatchQueue.main.async {if stamp == generation {status(line)}}
                        }
                    }
                }
            } catch {status("Error • Run ./dive setup and retry.")}
        }
    }
}

class Delegate:NSObject, NSApplicationDelegate {
    @objc func begin(){start()}
    @objc func halt(){stop()}
    @objc func quit(){NSApp.terminate(nil)}
    func applicationWillTerminate(_ notification:Notification){stop()}
    func applicationDidFinishLaunching(_ notification:Notification) {
        bubble.level = .floating
        bubble.ignoresMouseEvents = true
        bubble.collectionBehavior = [.canJoinAllSpaces,.fullScreenAuxiliary]
        label.frame = NSRect(x:14,y:8,width:402,height:98)
        label.font = .systemFont(ofSize:16, weight:.medium)
        bubble.contentView?.addSubview(label)
        menu.addItem(state);menu.addItem(details);menu.addItem(.separator())
        for (title,action) in [("Start / restart listening",#selector(begin)),("Stop",#selector(halt)),("Quit",#selector(quit))] {
            let option = menu.addItem(withTitle:title, action:action, keyEquivalent:"")
            option.target = self
        }
        item.menu = menu
        stop()
        let args = CommandLine.arguments
        if args.contains("--probe") {
            let result = "screen=\(CGPreflightScreenCaptureAccess()) ax=\(AXIsProcessTrusted()) input=\(CGPreflightListenEventAccess()) mic=\(AVCaptureDevice.authorizationStatus(for:.audio).rawValue)"
            try? result.write(to:root.appendingPathComponent("build/permissions"),atomically:true,encoding:.utf8)
            quit()
        } else if args.contains("--start") {start()}
    }
}
let app = NSApplication.shared
let delegate = Delegate()
app.delegate = delegate
app.run()
