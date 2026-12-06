import QtQuick
import ".."

// StudioStore: centralized reactive state hub for OpenInfer Studio 2.0.
// Replaces duplicated per-page fetches, sibling-page reach-ins, and hidden
// TextEdit clipboard hacks with a single authoritative client store.
Item {
    id: store
    visible: false

    property var api
    property var events

    // Authoritative collections
    property var models: []
    property var instances: []
    property var mediaServers: []
    property var runtimes: []
    property var downloads: []
    property var quantJobs: []
    property var workflowRuns: []
    property var hardware: null
    property var recommendation: null
    property var settings: ({})
    property var serverStatus: ({ "running": false, "config": null, "clients": [] })
    property var appStatus: null
    property var toolsCatalog: ({
        "config": {
            "enabled": false, "approval_mode": "ask", "allowed_roots": [],
            "command_timeout_sec": 30, "max_iterations": 10, "builtins": {}
        },
        "builtin_groups": [],
        "active_tools": [],
        "pending_approvals": []
    })
    property var mcpServers: []

    readonly property bool toolsEnabled: !!(store.toolsCatalog && store.toolsCatalog.config && store.toolsCatalog.config.enabled)
    readonly property var activeTools: (store.toolsCatalog && store.toolsCatalog.active_tools) ? store.toolsCatalog.active_tools : []
    readonly property int activeToolCount: store.activeTools.length
    readonly property int connectedMcpCount: {
        var n = 0
        var list = store.mcpServers || []
        for (var i = 0; i < list.length; i++) {
            if (list[i] && list[i].state === "connected") n++
        }
        return n
    }

    // Live telemetry maps (keyed by id)
    property var liveDownloadProgress: ({})
    property var liveQuantProgress: ({})
    property var liveActivity: ({})

    // Convenience derived properties
    property bool experimentalAudio: false
    property bool onboardingCompleted: true
    property bool onboardingPrompted: false
    property bool scanningLibrary: false

    readonly property var instancesByModel: {
        var map = {}
        var list = store.instances || []
        for (var i = 0; i < list.length; i++) {
            if (list[i] && list[i].model_id)
                map[list[i].model_id] = list[i]
        }
        return map
    }

    readonly property var mediaServersByModel: {
        var map = {}
        var list = store.mediaServers || []
        for (var i = 0; i < list.length; i++) {
            if (list[i] && list[i].model_id)
                map[list[i].model_id] = list[i]
        }
        return map
    }

    readonly property int activeInstanceCount: {
        var n = 0
        var inst = store.instances || []
        for (var i = 0; i < inst.length; i++) {
            var s = inst[i] && inst[i].state
            if (s === "ready" || s === "busy" || s === "loading" || s === "starting") n++
        }
        var ms = store.mediaServers || []
        for (var j = 0; j < ms.length; j++) {
            var m = ms[j] && ms[j].state
            if (m === "ready" || m === "starting") n++
        }
        return n
    }

    readonly property bool anyInstanceBusy: {
        var inst = store.instances || []
        for (var i = 0; i < inst.length; i++) {
            if (inst[i] && inst[i].state === "busy") return true
        }
        return false
    }

    readonly property int activeActivityCount: {
        var n = 0
        var dls = store.downloads || []
        for (var i = 0; i < dls.length; i++) {
            if (dls[i] && (dls[i].state === "active" || dls[i].state === "queued")) n++
        }
        var qjs = store.quantJobs || []
        for (var j = 0; j < qjs.length; j++) {
            if (qjs[j] && (qjs[j].state === "running" || qjs[j].state === "queued" || qjs[j].state === "pausing")) n++
        }
        var wrs = store.workflowRuns || []
        for (var k = 0; k < wrs.length; k++) {
            if (wrs[k] && (wrs[k].state === "running" || wrs[k].state === "queued")) n++
        }
        return n
    }

    readonly property var preferredRuntime: {
        var list = store.runtimes || []
        for (var i = 0; i < list.length; i++) {
            if (list[i] && list[i].preferred) return list[i]
        }
        for (var j = 0; j < list.length; j++) {
            if (list[j] && list[j].healthy) return list[j]
        }
        return list.length > 0 ? list[0] : null
    }

    readonly property double totalVramBytes: {
        if (!store.hardware || !store.hardware.gpus) return 0
        var total = 0
        for (var i = 0; i < store.hardware.gpus.length; i++)
            total += Number(store.hardware.gpus[i].vram_bytes || store.hardware.gpus[i].vram || 0)
        return total
    }

    readonly property double totalRamBytes: store.hardware ? Number(store.hardware.ram_total || 0) : 0
    readonly property double usedRamBytes: store.hardware
        ? Math.max(0, Number(store.hardware.ram_total || 0) - Number(store.hardware.ram_available || 0))
        : 0

    // Toast notification stream
    signal toastRequested(string text, string kind)
    signal onboardingRequested()
    signal openLoadStudioRequested(string modelId)
    signal openConsoleRequested(string modelId)
    signal openFailureRequested(string modelId)

    function toast(text, kind) {
        toastRequested(text, kind || "info")
    }

    // Single centralized clipboard (no duplicated hidden TextEdit per page).
    TextEdit { id: clipArea; visible: false }
    function copyText(text, label) {
        if (text === undefined || text === null || String(text) === "") return
        clipArea.text = String(text)
        clipArea.selectAll()
        clipArea.copy()
        if (label !== "")
            toast(label || "Copied to clipboard", "success")
    }

    // Model classification helpers driven by Go's ui_summary (with safe fallbacks).
    function modelById(id) {
        var list = store.models || []
        for (var i = 0; i < list.length; i++) {
            if (list[i] && list[i].id === id) return list[i]
        }
        return null
    }

    function modelKind(m) {
        if (!m) return "chat"
        if (m.ui_summary && m.ui_summary.kind) return m.ui_summary.kind
        var meta = m.metadata || {}
        if (m.modality === "diffusion" || meta.modality === "diffusion" || meta.diffusion_kind || meta.sd_family)
            return meta.diffusion_kind === "video" ? "diffusion_video" : "diffusion_image"
        if (meta.speculative_draft) return "speculative_draft"
        if (meta.is_reranker) return "reranker"
        if (meta.is_embedding) return "embedding"
        if (meta.is_diffusion) return "block_diffusion"
        return "chat"
    }

    function isChatModel(m) {
        if (!m) return false
        if (m.ui_summary) return !!m.ui_summary.can_chat
        var k = modelKind(m)
        return k === "chat" || k === "block_diffusion"
    }

    function isImageGenModel(m) {
        if (!m) return false
        if (m.ui_summary) return !!m.ui_summary.is_image_gen
        var k = modelKind(m)
        return k === "diffusion_image" || k === "diffusion_video"
    }

    function isLoopedModel(m) {
        if (!m) return false
        if (m.ui_summary && m.ui_summary.is_looped) return true
        return !!(m.metadata && m.metadata.loop && m.metadata.loop.is_looped)
    }

    function loopInfo(m) {
        if (!m) return null
        if (m.ui_summary && m.ui_summary.loop && m.ui_summary.loop.is_looped)
            return m.ui_summary.loop
        if (m.metadata && m.metadata.loop && m.metadata.loop.is_looped)
            return m.metadata.loop
        return null
    }

    function hasEngramModel(m) {
        if (!m) return false
        if (m.ui_summary && m.ui_summary.has_engram) return true
        return !!(m.metadata && m.metadata.engram && m.metadata.engram.has_engram)
    }

    function engramInfo(m) {
        if (!m) return null
        if (m.ui_summary && m.ui_summary.engram && m.ui_summary.engram.has_engram)
            return m.ui_summary.engram
        if (m.metadata && m.metadata.engram && m.metadata.engram.has_engram)
            return m.metadata.engram
        return null
    }

    function hasMTPModel(m) {
        if (!m) return false
        var k = modelKind(m)
        if (k === "speculative_draft" || k === "embedding" || k === "reranker") return false
        if (m.ui_summary && m.ui_summary.has_mtp) return true
        var meta = m.metadata || {}
        return !!(meta.has_mtp || (meta.nextn_predict_layers || 0) > 0)
    }

    function nextnLayers(m) {
        if (!m) return 0
        if (m.ui_summary && (m.ui_summary.nextn_predict_layers || 0) > 0)
            return m.ui_summary.nextn_predict_layers
        var meta = m.metadata || {}
        return Number(meta.nextn_predict_layers || 0)
    }

    function modelBadges(m) {
        if (!m) return []
        if (m.ui_summary && m.ui_summary.badges && m.ui_summary.badges.length > 0)
            return m.ui_summary.badges
        var out = []
        if (m.quantization) out.push(m.quantization)
        return out
    }

    function chatModels() {
        var list = store.models || []
        var out = []
        for (var i = 0; i < list.length; i++) {
            if (isChatModel(list[i])) out.push(list[i])
        }
        return out
    }

    function instanceState(modelId) {
        if (!modelId) return ""
        var inst = store.instancesByModel[modelId]
        if (inst) return inst.state || ""
        var ms = store.mediaServersByModel[modelId]
        if (ms) return ms.state || ""
        return ""
    }

    // ---- Backend refresh methods ----

    function reloadAll() {
        refreshModels()
        refreshInstances()
        refreshMediaServers()
        refreshRuntimes()
        refreshDownloads()
        refreshQuantJobs()
        refreshWorkflowRuns()
        refreshSettings()
        refreshTools()
        refreshMCPServers()
        refreshHardware(false)
        refreshServerStatus()
        api.get("/api/v1/status", function(st, data) {
            if (st === 200 && data) store.appStatus = data
        })
    }

    function refreshModels() {
        if (!api) return
        api.get("/api/v1/models", function(st, data) {
            if (st === 200 && data) store.models = data.models || []
        })
    }

    function scanModels() {
        if (!api || store.scanningLibrary) return
        store.scanningLibrary = true
        api.post("/api/v1/models/scan", {}, function(st, data) {
            store.scanningLibrary = false
            if (st === 200) {
                refreshModels()
                toast("Library scan complete (" + ((data && data.models) || 0) + " models)", "success")
            } else {
                toast("Library scan failed", "error")
            }
        })
    }

    function refreshInstances() {
        if (!api) return
        api.get("/api/v1/instances", function(st, data) {
            if (st === 200 && data) store.instances = data.instances || []
        })
    }

    function refreshMediaServers() {
        if (!api) return
        api.get("/api/v1/media/servers", function(st, data) {
            store.mediaServers = (st === 200 && data) ? (data.servers || []) : []
        })
    }

    function refreshRuntimes() {
        if (!api) return
        api.get("/api/v1/runtimes", function(st, data) {
            if (st === 200 && data) store.runtimes = data.runtimes || []
        })
    }

    function refreshDownloads() {
        if (!api) return
        api.get("/api/v1/downloads", function(st, data) {
            if (st === 200 && data)
                store.downloads = AppTheme.keepRows(store.downloads, data.downloads || [])
        })
    }

    function refreshQuantJobs() {
        if (!api) return
        api.get("/api/v1/quantize/jobs", function(st, data) {
            if (st === 200 && data)
                store.quantJobs = AppTheme.keepRows(store.quantJobs, data.jobs || [])
        })
    }

    function refreshWorkflowRuns() {
        if (!api) return
        api.get("/api/v1/workflow/runs", function(st, data) {
            if (st === 200 && data)
                store.workflowRuns = (data.runs || []).slice(0, 25)
        })
    }

    function refreshSettings() {
        if (!api) return
        api.get("/api/v1/settings", function(st, data) {
            if (st !== 200 || !data) return
            store.settings = data
            var theme = data["ui.theme"] || "system"
            if (AppTheme.mode !== theme) AppTheme.mode = theme
            store.experimentalAudio = (data["experimental.audio_models"] || "0") === "1"
            store.onboardingCompleted = (data["onboarding.completed"] || "0") === "1"
            maybePromptOnboarding()
        })
    }

    function setSetting(key, value, cb) {
        var v = String(value)
        api.put("/api/v1/settings/" + key, { "value": v }, function(st, data) {
            if (st === 200) {
                var next = Object.assign({}, store.settings)
                next[key] = v
                store.settings = next
                if (key === "ui.theme") AppTheme.mode = v
                if (key === "experimental.audio_models") store.experimentalAudio = (v === "1")
                if (key === "onboarding.completed") store.onboardingCompleted = (v === "1")
            }
            if (cb) cb(st, data)
        })
    }

    function refreshHardware(force) {
        if (!api) return
        api.get("/api/v1/hardware" + (force ? "?refresh=1" : ""), function(st, data) {
            if (st === 200 && data) {
                store.hardware = data.hardware
                store.recommendation = data.recommendation
            } else if (!store.hardware) {
                store.hardware = {}
            }
            maybePromptOnboarding()
        })
    }

    function refreshServerStatus() {
        if (!api) return
        api.get("/api/v1/server", function(st, data) {
            if (st === 200 && data) store.serverStatus = data
        })
    }

    function refreshTools() {
        if (!api) return
        api.get("/api/v1/tools", function(st, data) {
            if (st === 200 && data) store.toolsCatalog = data
        })
    }

    function refreshMCPServers() {
        if (!api) return
        api.get("/api/v1/mcp/servers", function(st, data) {
            if (st === 200 && data) store.mcpServers = data.servers || []
        })
    }

    function updateToolsConfig(patch, cb) {
        if (!api) return
        api.put("/api/v1/tools/config", patch, function(st, data) {
            if (st === 200 && data) {
                store.toolsCatalog = data
                store.refreshSettings()
            } else if (st >= 400) {
                store.toast((data && (data.detail || data.error)) || "Failed to update tool settings", "error")
            }
            if (cb) cb(st, data)
        })
    }

    function maybePromptOnboarding() {
        if (store.onboardingCompleted || store.onboardingPrompted) return
        if (store.hardware === null && store.recommendation === null) return
        store.onboardingPrompted = true
        api.get("/api/v1/runtimes", function(rst, rdata) {
            var rts = (rst === 200 && rdata) ? (rdata.runtimes || []) : []
            if (rts.length > 0) {
                setSetting("onboarding.completed", "1")
                return
            }
            onboardingRequested()
        })
    }

    function quickLoadModel(modelId) {
        var m = modelById(modelId)
        if (!m) return
        if (isImageGenModel(m)) {
            api.post("/api/v1/models/" + modelId + "/media/server/start", {}, function(st, data) {
                if (st === 200 || st === 202) {
                    toast("Starting diffusion server for " + (m.alias || m.id), "info")
                    refreshMediaServers()
                } else {
                    toast((data && (data.detail || data.error)) || "Could not start diffusion server", "error")
                    openLoadStudioRequested(modelId)
                }
            })
            return
        }
        // Load with model's saved default preset (or backend defaults).
        api.get("/api/v1/models/" + modelId + "/presets", function(pst, pdata) {
            var body = {}
            if (pst === 200 && pdata && pdata.presets) {
                for (var i = 0; i < pdata.presets.length; i++) {
                    if (pdata.presets[i].is_default && pdata.presets[i].settings) {
                        body = pdata.presets[i].settings
                        break
                    }
                }
            }
            api.post("/api/v1/models/" + modelId + "/load", body, function(st, data) {
                if (st === 202 || st === 200) {
                    toast("Loading " + (m.alias || m.id) + "…", "info")
                    refreshInstances()
                } else {
                    toast((data && (data.detail || data.error)) || "Failed to start model", "error")
                    openLoadStudioRequested(modelId)
                }
            })
        })
    }

    function unloadModel(modelId) {
        var m = modelById(modelId)
        if (m && isImageGenModel(m)) {
            api.post("/api/v1/models/" + modelId + "/media/server/stop", {}, function() {
                refreshMediaServers()
                toast("Stopped " + (m.alias || modelId), "info")
            })
            return
        }
        api.post("/api/v1/models/" + modelId + "/unload", {}, function() {
            refreshInstances()
            toast("Unloaded " + (m ? (m.alias || modelId) : modelId), "info")
        })
    }

    // ---- WebSocket event routing ----
    Connections {
        target: store.events
        function onReconnected() { store.reloadAll() }
        function onEventReceived(name, payload) {
            if (!payload) payload = {}
            switch (name) {
            case "instance.state_changed":
            case "instance.updated":
                store.refreshInstances()
                if (payload.state === "failed" || payload.state === "crashed") {
                    store.toast((payload.model_alias || payload.model_id || "Model") + " failed to load", "error")
                }
                break
            case "instance.activity":
                if (payload.model_id) {
                    var nextAct = Object.assign({}, store.liveActivity)
                    nextAct[payload.model_id] = payload
                    store.liveActivity = nextAct
                }
                break
            case "media.server_state":
            case "media.server_starting":
            case "media.server_ready":
            case "media.server_error":
            case "media.server_stopped":
                store.refreshMediaServers()
                break
            case "library.scanned":
            case "library.model_imported":
            case "library.model_updated":
                store.refreshModels()
                break
            case "download.progress":
                if (payload.id) {
                    var dp = Object.assign({}, store.liveDownloadProgress)
                    dp[payload.id] = payload
                    store.liveDownloadProgress = dp
                    if (!dlThrottle.running) dlThrottle.start()
                }
                break
            case "download.state_changed":
                store.refreshDownloads()
                if (payload.state === "complete") {
                    store.refreshModels()
                    store.toast((payload.label || "Download") + " is ready in your library", "success")
                } else if (payload.state === "failed") {
                    store.toast("Download failed: " + (payload.label || ""), "error")
                }
                break
            case "quant.progress":
                if (payload.id) {
                    var qp = Object.assign({}, store.liveQuantProgress)
                    qp[payload.id] = payload
                    store.liveQuantProgress = qp
                }
                break
            case "quant.state_changed":
                store.refreshQuantJobs()
                if (payload.state === "complete") {
                    store.refreshModels()
                    store.toast((payload.ftype || "Quantized model") + " is ready in your library", "success")
                } else if (payload.state === "failed") {
                    store.toast("Quantization failed" + (payload.error ? ": " + payload.error : ""), "error")
                }
                break
            case "runtime.installed":
                store.refreshRuntimes()
                store.toast("Runtime installed: " + (payload.id || ""), "success")
                break
            case "workflow.run_queued":
            case "workflow.run_started":
            case "workflow.run_finished":
                store.refreshWorkflowRuns()
                break
            case "mcp.server_state":
                store.refreshMCPServers()
                store.refreshTools()
                if (payload.state === "error" && payload.error) {
                    store.toast("MCP " + (payload.name || "server") + ": " + payload.error, "error")
                }
                break
            case "tools.updated":
                store.refreshTools()
                break
            }
        }
    }

    Timer {
        id: dlThrottle
        interval: 900
        onTriggered: store.refreshDownloads()
    }

    // Gentle fallback poll when background activity is in flight
    Timer {
        interval: 3000
        repeat: true
        running: store.activeActivityCount > 0 || store.activeInstanceCount > 0
        onTriggered: {
            if (store.activeActivityCount > 0) {
                store.refreshDownloads()
                store.refreshQuantJobs()
            }
        }
    }
}
