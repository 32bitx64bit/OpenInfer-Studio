import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Load Studio Slide-Over Drawer: replaces the 2,085-line LoadConfigDialog modal.
// Sticky live Dual VRAM+RAM Memory Estimator (loop-aware!), 4 clean LLM tabs
// (Overview, Loop & Arch, Perf & Spec, Expert & CLI), presets, and a dedicated
// sd.cpp LoadDiffusionPanel.
Drawer {
    id: root
    property var store
    property var api
    property var events

    signal loaded()
    signal openRuntimes()

    edge: Qt.RightEdge
    y: 0
    width: Math.min(720, parent ? parent.width - 48 : 720)
    height: parent ? parent.height : 740
    modal: true
    Overlay.modal: Rectangle { color: AppTheme.overlay }

    background: Rectangle {
        color: AppTheme.bg
        border.color: AppTheme.border
    }

    property string modelId: ""
    property var model: null
    property var presets: []
    property var draftCandidates: []
    property bool draftFiltered: true
    property var preview: null
    property var estimate: null
    property string loadError: ""
    property string currentTab: "overview" // overview | loop | perf | expert
    property bool presetsLoaded: false
    property bool presetApplied: false
    property bool mtpUserTouched: false

    // LLM LoadSettings state
    property var settings: defaultLLMSettings()

    // Diffusion sd.cpp state
    property var sdSettings: ({})
    property var sdComponents: []
    property string sdSourceRepo: ""
    property int sdMissingCount: 0
    property double sdMissingBytes: 0
    property bool sdFetching: false
    property string sdFetchDownloadId: ""
    property int sdPreviewSeq: 0

    readonly property bool isImageGen: !!(root.model && root.store && root.store.isImageGenModel(root.model))
    readonly property var loopMeta: (root.model && root.store) ? root.store.loopInfo(root.model) : null
    readonly property bool isLooped: !!(loopMeta && loopMeta.is_looped)
    readonly property var engramMeta: (root.model && root.store) ? root.store.engramInfo(root.model) : null
    readonly property bool hasEngram: !!(engramMeta && engramMeta.has_engram)
        || !!(root.estimate && (root.estimate.engram_bytes || 0) > 0)
    readonly property bool hasProjector: !!(root.model && root.model.projector_path && root.model.projector_path !== "")
    readonly property bool isEmbedding: {
        if (!root.model || !root.store) return false
        var k = root.store.modelKind(root.model)
        return k === "embedding" || k === "reranker"
    }
    readonly property bool hasMTP: {
        if (root.isEmbedding || root.isImageGen) return false
        if (root.model && root.store && root.store.hasMTPModel(root.model)) return true
        return !!(root.estimate && root.estimate.has_mtp)
    }
    readonly property int nextnLayers: {
        var n = (root.model && root.store) ? root.store.nextnLayers(root.model) : 0
        if (n > 0) return n
        return root.estimate ? Number(root.estimate.nextn_predict_layers || 0) : 0
    }
    readonly property bool builtinMTPActive: root.settings.spec_type === "draft-mtp" && !(root.settings.draft_model && root.settings.draft_model !== "")
    readonly property bool canPreserve: !!(root.model && root.model.ui_summary && root.model.ui_summary.can_preserve_reasoning)
    readonly property bool speculativeEnabled: !!(root.settings.draft_model && root.settings.draft_model !== "")
        || !!(root.settings.spec_type && root.settings.spec_type !== "")

    readonly property var selectedRuntimeObj: {
        var rts = (root.store && root.store.runtimes) ? root.store.runtimes : []
        var id = root.settings.runtime_id || (root.model ? (root.model.pinned_runtime || "") : "")
        if (id !== "") {
            for (var i = 0; i < rts.length; i++) {
                if (rts[i].id === id) return rts[i]
            }
        }
        return root.store ? root.store.preferredRuntime : null
    }
    readonly property bool runtimeTooOldForLoop: {
        if (!root.isLooped || !root.loopMeta || !(root.loopMeta.min_runtime_build > 0)) return false
        var rt = root.selectedRuntimeObj
        if (!rt || !(rt.build_number > 0)) return false
        return rt.build_number < root.loopMeta.min_runtime_build
    }
    readonly property bool runtimeSupportsNLoops: {
        var rt = root.selectedRuntimeObj
        return !!(rt && rt.capabilities && rt.capabilities.indexOf("n-loops") >= 0)
    }
    readonly property bool runtimeSupportsEarlyExit: {
        var rt = root.selectedRuntimeObj
        return !!(rt && rt.capabilities && rt.capabilities.indexOf("early-exit-threshold") >= 0)
    }
    readonly property bool runtimeSupportsEngram: {
        var rt = root.selectedRuntimeObj
        if (!rt) return false
        if (rt.supports_engram_offload) return true
        return !!(rt.capabilities && (rt.capabilities.indexOf("lazy-mode") >= 0 || rt.capabilities.indexOf("ngram-load-mode") >= 0))
    }
    readonly property bool runtimeSupportsSpecType: {
        var rt = root.selectedRuntimeObj
        if (!rt) return true // allow before runtimes load; backend gates strictly
        return !!(rt.capabilities && rt.capabilities.indexOf("spec-type") >= 0)
    }
    readonly property bool runtimeSupportsDraftPMin: {
        var rt = root.selectedRuntimeObj
        return !!(rt && rt.capabilities && rt.capabilities.indexOf("draft-p-min") >= 0)
    }

    function defaultLLMSettings() {
        return {
            "context_length": 4096, "gpu_offload": "all", "gpu_layers": 0,
            "engram_offload": "auto",
            "threads": 0, "threads_batch": 0, "flash_attention": "auto",
            "parallel": 0, "batch_size": 0, "ubatch_size": 0,
            "cache_type_k": "", "cache_type_v": "",
            "no_mmap": false, "mlock": false, "numa": "",
            "main_gpu": -1, "device": "", "split_mode": "", "tensor_split": "",
            "cont_batching": null, "cache_reuse": 0, "prio": -2, "poll": -1,
            "cpu_moe": false, "n_cpu_moe": 0,
            "kv_offload": "", "op_offload": "", "kv_unified": "",
            "swa_full": false, "fit": "", "no_warmup": false,
            "rope_scaling": "", "rope_freq_base": 0, "rope_freq_scale": 0,
            "sleep_idle_seconds": 0, "alias": "", "raw_args": "",
            "jinja": false, "no_mmproj": false, "no_mmproj_offload": false,
            "reasoning_preserve": null,
            "draft_model": "", "draft_max": 0, "draft_min": 0, "draft_p_min": 0, "spec_type": "",
            "embedding": null, "pooling": "",
            "loop_count": 0, "early_exit_threshold": 0,
            "runtime_id": "", "save_on_success": true
        }
    }

    function defaultSDSettings(m) {
        return {
            "threads": 0, "vae": "", "taesd": "", "esrgan": "", "control_net": "",
            "llm": "", "llm_vision": "", "t5xxl": "",
            "clip_l": "", "clip_g": "", "clip_vision": "", "tokenizer": "",
            "lora_model_dir": "",
            "flash_attention": true, "vae_tiling": true, "temporal_tiling": false,
            "weight_type": "", "vae_format": "", "backend": "", "params_backend": "",
            "max_vram": "", "auto_fit": "", "offload_to_cpu": false,
            "mmap": false, "eager_load": false,
            "diffusion_conv_direct": false, "vae_conv_direct": false,
            "raw_args": "", "runtime_id": (m && m.pinned_runtime) || "",
            "save_on_success": true
        }
    }

    function openFor(mOrId) {
        var m = typeof mOrId === "string"
            ? (root.store ? root.store.modelById(mOrId) : null)
            : mOrId
        if (!m) return
        root.model = m
        root.modelId = m.id
        root.loadError = ""
        root.preview = null
        root.estimate = null
        root.presets = []
        root.presetsLoaded = false
        root.presetApplied = false
        root.mtpUserTouched = false
        root.currentTab = "overview"

        if (root.store && root.store.isImageGenModel(m)) {
            root.sdSettings = root.defaultSDSettings(m)
            root.sdComponents = []
            root.sdSourceRepo = ""
            root.sdMissingCount = 0
            root.sdMissingBytes = 0
            root.sdFetching = false
            root.api.get("/api/v1/models/" + m.id + "/presets", function(st, data) {
                if (st !== 200 || root.modelId !== m.id) return
                root.presets = (data && data.presets) || []
                for (var i = 0; i < root.presets.length; i++) {
                    if (root.presets[i].name === "Last known good" || root.presets[i].is_default) {
                        var merged = Object.assign(root.defaultSDSettings(m), root.presets[i].settings || {})
                        root.sdSettings = merged
                        break
                    }
                }
                root.refreshDiffusion(false)
            })
            open()
            root.refreshDiffusion(false)
            return
        }

        // LLM / Looped path
        var s = root.defaultLLMSettings()
        s.alias = m.alias || ""
        s.runtime_id = m.pinned_runtime || ""
        if (m.ui_summary && m.ui_summary.needs_jinja) s.jinja = true
        if (m.ui_summary && m.ui_summary.can_preserve_reasoning) s.reasoning_preserve = true
        if (m.ui_summary && m.ui_summary.is_looped) {
            s.flash_attention = "on"
            s.cache_type_k = "q8_0"
            s.cache_type_v = "q8_0"
            s.context_length = Math.min(32768, m.context_length > 0 ? m.context_length : 32768)
        }
        if (m.ui_summary && (m.ui_summary.kind === "embedding" || m.ui_summary.kind === "reranker")) {
            s.embedding = true
            s.pooling = m.ui_summary.kind === "reranker" ? "rank" : ""
        }
        root.settings = s
        if (!root.isEmbedding && root.store && root.store.hasMTPModel(m) && root.runtimeSupportsSpecType) {
            // Enable built-in fused MTP by default; saved presets override below.
            var mtpInit = Object.assign({}, root.settings)
            mtpInit.spec_type = "draft-mtp"
            mtpInit.draft_max = 2
            root.settings = mtpInit
        }

        root.api.get("/api/v1/models/" + m.id + "/draft-candidates", function(st, data) {
            if (st === 200 && root.modelId === m.id) {
                root.draftCandidates = (data && data.candidates) || []
                root.draftFiltered = !data || data.filtered !== false
            }
        })
        root.api.get("/api/v1/models/" + m.id + "/presets", function(st, data) {
            if (st !== 200 || root.modelId !== m.id) return
            root.presetsLoaded = true
            root.presets = (data && data.presets) || []
            for (var i = 0; i < root.presets.length; i++) {
                if (root.presets[i].name === "Last known good" || root.presets[i].is_default) {
                    root.presetApplied = true
                    root.applyPreset(root.presets[i])
                    break
                }
            }
            root.maybeAutoEnableMTP()
            root.scheduleRefresh()
        })
        open()
        root.scheduleRefresh()
    }

    function maybeAutoEnableMTP() {
        if (!root.presetsLoaded || root.presetApplied || root.mtpUserTouched) return
        if (!root.hasMTP || root.isEmbedding || !root.runtimeSupportsSpecType) return
        if (root.settings.spec_type || root.settings.draft_model) return
        var next = Object.assign({}, root.settings)
        next.spec_type = "draft-mtp"
        next.draft_max = 2
        root.settings = next
        scheduleRefresh()
    }

    function setBuiltinMTP(enabled) {
        root.mtpUserTouched = true
        var next = Object.assign({}, root.settings)
        if (enabled) {
            next.draft_model = ""
            next.spec_type = "draft-mtp"
            if (!(next.draft_max > 0)) next.draft_max = 2
        } else {
            if (next.spec_type === "draft-mtp" && !next.draft_model) {
                next.spec_type = ""
                next.draft_max = 0
                next.draft_min = 0
                next.draft_p_min = 0
            }
        }
        root.settings = next
        scheduleRefresh()
    }

    function setSetting(key, value) {
        var next = Object.assign({}, root.settings)
        next[key] = value
        root.settings = next
        scheduleRefresh()
    }

    function applyPreset(p) {
        if (!p || !p.settings) return
        var next = Object.assign(root.defaultLLMSettings(), p.settings)
        if (!next.alias && root.model) next.alias = root.model.alias || ""
        if (!next.runtime_id && root.model) next.runtime_id = root.model.pinned_runtime || ""
        root.settings = next
        scheduleRefresh()
    }

    function applyLoopedSafePreset() {
        var next = Object.assign({}, root.settings)
        next.flash_attention = "on"
        next.cache_type_k = "q8_0"
        next.cache_type_v = "q8_0"
        next.ubatch_size = 256
        next.cpu_moe = false
        next.n_cpu_moe = 0
        next.jinja = true
        if (next.context_length > 32768 || next.context_length <= 0)
            next.context_length = 32768
        root.settings = next
        scheduleRefresh()
        if (root.store) root.store.toast("Applied Looped Safe Preset (-fa on, q8_0 KV, ubatch 256)", "success")
    }

    function maxLayers() {
        if (root.loopMeta && root.loopMeta.physical_layers > 0) return root.loopMeta.physical_layers
        var md = root.model ? root.model.metadata : null
        return (md && md.block_count > 0) ? md.block_count : 99
    }

    function maxCtx() {
        var mc = root.model && root.model.context_length > 0 ? root.model.context_length : 131072
        return Math.min(mc, 1048576)
    }

    function runtimeChoices() {
        var rts = (root.store && root.store.runtimes) ? root.store.runtimes : []
        var llmRts = rts.filter(function(r) {
            return String(r.executable_path || "").toLowerCase().indexOf("sd-server") < 0
        })
        return [{ "id": "", "label": "Auto (pinned or preferred)" }].concat(llmRts.map(function(r) {
            var lbl = (r.build || r.id) + " · " + String(r.backend || "cpu").toUpperCase()
            if (r.supports_looped) lbl += " · Looped ✓"
            if (r.supports_engram_offload) lbl += " · Engram ✓"
            if (r.preferred) lbl += " ★"
            return { "id": r.id, "label": lbl }
        }))
    }

    function runtimeIndex() {
        var list = runtimeChoices()
        var want = root.settings.runtime_id || ""
        for (var i = 0; i < list.length; i++) if (list[i].id === want) return i
        return 0
    }

    function draftChoices() {
        var list = [{ "id": "", "alias": "None (disabled)", "primary_path": "" }]
        return list.concat(root.draftCandidates || [])
    }

    function draftIndex() {
        var path = root.settings.draft_model || ""
        var list = draftChoices()
        for (var i = 0; i < list.length; i++) if ((list[i].primary_path || "") === path) return i
        return 0
    }

    Timer { id: refreshTimer; interval: 280; onTriggered: root.refreshNow() }
    function scheduleRefresh() { refreshTimer.restart() }

    function refreshNow() {
        if (!root.modelId || !root.api || root.isImageGen) return
        var mid = root.modelId
        root.api.post("/api/v1/models/" + mid + "/preview", root.settings, function(st, data) {
            if (st === 200 && root.modelId === mid) root.preview = data
        })
        root.api.post("/api/v1/models/" + mid + "/estimate", root.settings, function(st, data) {
            if (st === 200 && root.modelId === mid) {
                root.estimate = data
                root.maybeAutoEnableMTP()
            }
        })
    }

    Timer { id: sdRefreshTimer; interval: 300; onTriggered: root.refreshDiffusion(false) }
    function refreshDiffusion(startWhenReady) {
        if (!root.modelId || !root.api || !root.isImageGen) return
        var mid = root.modelId
        var seq = ++root.sdPreviewSeq
        root.api.post("/api/v1/models/" + mid + "/preview", root.sdSettings, function(st, data) {
            if (root.modelId !== mid || seq !== root.sdPreviewSeq) return
            if (st !== 200) {
                root.loadError = (data && (data.detail || data.error)) || ("Preview failed: HTTP " + st)
                return
            }
            root.preview = data
            root.loadError = ""
            root.sdComponents = data.components || []
            root.sdSourceRepo = data.source_repo || ""
            root.sdMissingCount = data.components_missing || 0
            root.sdMissingBytes = data.components_missing_bytes || 0
            if (startWhenReady && data.can_load === true && root.opened) root.submitLoad()
        })
        root.api.post("/api/v1/models/" + mid + "/estimate", root.sdSettings, function(st, data) {
            if (st === 200 && root.modelId === mid) root.estimate = data
        })
    }

    function fetchMissingSDComponents() {
        var files = []
        for (var i = 0; i < root.sdComponents.length; i++) {
            var c = root.sdComponents[i]
            if (c.status === "missing" && c.repo_path)
                files.push({ "path": c.repo_path, "size": c.size || 0 })
        }
        if (files.length === 0 || !root.sdSourceRepo) return
        root.sdFetching = true
        root.api.post("/api/v1/downloads", {
            "kind": "model", "label": root.sdSourceRepo + " pipeline components",
            "repo": root.sdSourceRepo, "group": "components", "files": files
        }, function(st, data) {
            if (st !== 201) {
                root.sdFetching = false
                root.loadError = (data && (data.detail || data.error)) || ("HTTP " + st)
            } else {
                root.sdFetchDownloadId = (data && data.id) || ""
            }
        })
    }

    Connections {
        target: root.events
        function onEventReceived(name, payload) {
            if (name === "download.state_changed" && root.sdFetching && payload) {
                if (root.sdFetchDownloadId && payload.id !== root.sdFetchDownloadId) return
                if (payload.state === "complete") {
                    root.sdFetching = false
                    root.sdFetchDownloadId = ""
                    if (root.opened && root.isImageGen) root.refreshDiffusion(true)
                } else if (payload.state === "failed" || payload.state === "canceled") {
                    root.sdFetching = false
                    root.loadError = "Component download " + payload.state
                }
            }
        }
    }

    function submitLoad() {
        if (!root.modelId || !root.api) return
        root.loadError = ""
        if (root.isImageGen) {
            root.api.post("/api/v1/models/" + root.modelId + "/media/server/start", root.sdSettings, function(st, data) {
                if (st === 200 || st === 202) {
                    if (root.store) {
                        root.store.refreshMediaServers()
                        root.store.toast("Starting diffusion server…", "info")
                    }
                    root.loaded()
                    root.close()
                } else {
                    root.loadError = (data && (data.detail || data.error)) || ("HTTP " + st)
                }
            })
            return
        }
        root.api.post("/api/v1/models/" + root.modelId + "/load", root.settings, function(st, data) {
            if (st === 202 || st === 200) {
                if (root.store) {
                    root.store.refreshInstances()
                    root.store.toast("Loading " + (root.model ? (root.model.alias || root.modelId) : root.modelId) + "…", "info")
                }
                root.loaded()
                root.close()
            } else {
                root.loadError = (data && (data.detail || data.error)) || ("HTTP " + st)
            }
        })
    }

    // Save named preset dialog
    AppDialog {
        id: savePresetDialog
        title: "Save load preset"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: 360
        standardButtons: Dialog.Save | Dialog.Cancel
        AppTextField {
            id: presetNameField
            width: savePresetDialog.availableWidth
            placeholderText: "e.g. 32K Looped q8_0"
        }
        onAccepted: {
            var nm = presetNameField.text.trim()
            if (!nm || !root.modelId) return
            root.api.post("/api/v1/models/" + root.modelId + "/presets", {
                "name": nm,
                "settings": root.isImageGen ? root.sdSettings : root.settings,
                "is_default": false
            }, function(st) {
                if (st === 200) {
                    presetNameField.text = ""
                    if (root.store) root.store.toast("Saved preset \"" + nm + "\"", "success")
                    root.api.get("/api/v1/models/" + root.modelId + "/presets", function(pst, pdata) {
                        if (pst === 200) root.presets = (pdata && pdata.presets) || []
                    })
                }
            })
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ---- Sticky Header ----
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 58
            color: AppTheme.sidebar
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 18
                anchors.rightMargin: 12
                spacing: 10
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 2
                    RowLayout {
                        spacing: 8
                        Label {
                            text: root.model ? ("Load Studio — " + (root.model.alias || root.model.id)) : "Load Studio"
                            color: AppTheme.text
                            font.pixelSize: AppTheme.fontTitle
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                            Layout.maximumWidth: 440
                        }
                        Tag {
                            visible: root.isLooped
                            text: root.loopMeta ? ("Looped " + root.loopMeta.loop_count + "×") : "Looped"
                            tone: AppTheme.loop
                        }
                        Tag {
                            visible: root.hasEngram
                            text: "Engram"
                            tone: AppTheme.info
                        }
                        Tag {
                            visible: root.hasMTP
                            text: root.nextnLayers > 1 ? ("MTP · " + root.nextnLayers + "L") : "MTP"
                            tone: AppTheme.info
                        }
                    }
                    Label {
                        text: root.model
                            ? ((root.model.architecture || "model") + " · " + (root.model.quantization || "") + " · " + AppTheme.bytes(root.model.size_bytes))
                            : ""
                        color: AppTheme.textFaint
                        font.family: "monospace"
                        font.pixelSize: AppTheme.fontSmall
                    }
                }
                AppButton { text: "Save Preset"; flat: true; onClicked: savePresetDialog.open() }
                AppButton { text: "✕"; flat: true; onClicked: root.close() }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }
        }

        // ---- Sticky Live Dual VRAM + RAM Memory Budget Card ----
        Rectangle {
            Layout.fillWidth: true
            visible: root.estimate !== null
            implicitHeight: memCol.implicitHeight + 22
            color: AppTheme.surface
            ColumnLayout {
                id: memCol
                anchors.fill: parent
                anchors.margins: 12
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    Label {
                        text: "Live Memory Estimate"
                        color: AppTheme.text
                        font.weight: Font.DemiBold
                        font.pixelSize: AppTheme.fontSmall
                    }
                    Item { Layout.fillWidth: true }
                    Tag {
                        text: root.estimate
                            ? (root.estimate.fits ? ("Fits " + (root.estimate.budget_kind || "memory") + " ✓") : "Exceeds headroom")
                            : "…"
                        tone: root.estimate && root.estimate.fits ? AppTheme.success : AppTheme.danger
                    }
                }

                // Dual bars side by side
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 14

                    ColumnLayout {
                        visible: !!(root.estimate && (root.estimate.gpu_budget_bytes > 0 || root.estimate.gpu_bytes > 0))
                        Layout.fillWidth: true
                        spacing: 3
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "GPU VRAM"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                            Item { Layout.fillWidth: true }
                            Label {
                                text: root.estimate
                                    ? (AppTheme.bytes(root.estimate.gpu_bytes)
                                       + (root.estimate.gpu_budget_bytes > 0 ? " / " + AppTheme.bytes(root.estimate.gpu_budget_bytes) : ""))
                                    : ""
                                color: (root.estimate && root.estimate.fits_gpu === false) ? AppTheme.danger : AppTheme.text
                                font.family: "monospace"
                                font.weight: Font.DemiBold
                                font.pixelSize: AppTheme.fontSmall
                            }
                        }
                        AppProgressBar {
                            Layout.fillWidth: true
                            Layout.preferredHeight: 7
                            from: 0; to: 1
                            value: {
                                if (!root.estimate) return 0
                                var b = root.estimate.gpu_budget_bytes || 0
                                return b > 0 ? Math.min(1, (root.estimate.gpu_bytes || 0) / b) : (root.estimate.gpu_bytes > 0 ? 1 : 0)
                            }
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 3
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "System RAM"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                            Item { Layout.fillWidth: true }
                            Label {
                                text: root.estimate
                                    ? (AppTheme.bytes(root.estimate.cpu_bytes)
                                       + (root.estimate.cpu_budget_bytes > 0 ? " / " + AppTheme.bytes(root.estimate.cpu_budget_bytes) : ""))
                                    : ""
                                color: (root.estimate && root.estimate.fits_cpu === false) ? AppTheme.danger : AppTheme.text
                                font.family: "monospace"
                                font.weight: Font.DemiBold
                                font.pixelSize: AppTheme.fontSmall
                            }
                        }
                        AppProgressBar {
                            Layout.fillWidth: true
                            Layout.preferredHeight: 7
                            from: 0; to: 1
                            value: {
                                if (!root.estimate) return 0
                                var b = root.estimate.cpu_budget_bytes || 0
                                return b > 0 ? Math.min(1, (root.estimate.cpu_bytes || 0) / b) : 0
                            }
                        }
                    }
                }

                // Breakdown + Looped Safe Preset shortcut
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 10
                    Label {
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                        font.family: "monospace"
                        font.pixelSize: AppTheme.fontSmall
                        color: AppTheme.textFaint
                        text: {
                            if (!root.estimate) return ""
                            var parts = ["Weights " + AppTheme.bytes(root.estimate.weights_bytes)]
                            if ((root.estimate.engram_bytes || 0) > 0) {
                                var egLoc = String(root.estimate.engram_offload || "ram").toUpperCase()
                                parts.push("Engram " + AppTheme.bytes(root.estimate.engram_bytes) + " (" + egLoc + ")")
                            }
                            if (root.estimate.kv_cache_bytes > 0) {
                                var kv = "KV " + AppTheme.bytes(root.estimate.kv_cache_bytes)
                                if (root.estimate.effective_kv_layers > 0 && root.estimate.loop_kv_bytes > 0)
                                    kv += " (" + root.estimate.effective_kv_layers + "L eff, +" + AppTheme.bytes(root.estimate.loop_kv_bytes) + " loop)"
                                parts.push(kv)
                            }
                            if (root.estimate.projector_bytes > 0) parts.push("Proj " + AppTheme.bytes(root.estimate.projector_bytes))
                            if (root.estimate.draft_weights_bytes > 0) parts.push("Draft " + AppTheme.bytes(root.estimate.draft_weights_bytes))
                            parts.push("Compute " + AppTheme.bytes(root.estimate.compute_bytes))
                            return parts.join(" · ")
                        }
                    }
                    AppButton {
                        visible: root.isLooped && !root.isImageGen
                        text: "Apply Looped Safe Preset"
                        flat: true
                        onClicked: root.applyLoopedSafePreset()
                    }
                }

                Label {
                    visible: !!(root.estimate && root.estimate.note)
                    Layout.fillWidth: true
                    text: root.estimate ? (root.estimate.note || "") : ""
                    color: root.isLooped ? AppTheme.loop : AppTheme.textDim
                    font.pixelSize: AppTheme.fontSmall
                    wrapMode: Text.WordWrap
                }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }
        }

        // ---- 4 Focused Tabs (LLM only) ----
        Rectangle {
            visible: !root.isImageGen
            Layout.fillWidth: true
            Layout.preferredHeight: 42
            color: AppTheme.sidebar
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                spacing: 6
                Repeater {
                    model: [
                        { "id": "overview", "label": "1. Overview" },
                        { "id": "loop",     "label": root.isLooped ? "2. Loop & Arch" : "2. Architecture" },
                        { "id": "perf",     "label": "3. Perf & Spec" },
                        { "id": "expert",   "label": "4. Expert & CLI" }
                    ]
                    delegate: FilterChip {
                        required property var modelData
                        text: modelData.label
                        active: root.currentTab === modelData.id
                        tone: (modelData.id === "loop" && root.isLooped) ? AppTheme.loop : AppTheme.accent
                        onClicked: root.currentTab = modelData.id
                    }
                }
                Item { Layout.fillWidth: true }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }
        }

        // ---- Scrollable Body ----
        Flickable {
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: width
            contentHeight: tabBody.implicitHeight + 36
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            ColumnLayout {
                id: tabBody
                x: 18; y: 16
                width: parent.width - 36
                spacing: 14

                // Dedicated Diffusion View
                LoadDiffusionPanel {
                    visible: root.isImageGen
                    Layout.fillWidth: true
                    store: root.store
                    api: root.api
                    model: root.model
                    sdSettings: root.sdSettings
                    preview: root.preview
                    components: root.sdComponents
                    sourceRepo: root.sdSourceRepo
                    missingCount: root.sdMissingCount
                    missingBytes: root.sdMissingBytes
                    fetching: root.sdFetching
                    errorText: root.loadError
                    onSettingChanged: function(k, v) {
                        var next = Object.assign({}, root.sdSettings)
                        next[k] = v
                        root.sdSettings = next
                        sdRefreshTimer.restart()
                    }
                    onFetchMissingRequested: root.fetchMissingSDComponents()
                }

                // ========== TAB 1: OVERVIEW ==========
                ColumnLayout {
                    visible: !root.isImageGen && root.currentTab === "overview"
                    Layout.fillWidth: true
                    spacing: 12

                    // Preset bar
                    RowLayout {
                        visible: root.presets.length > 0
                        Layout.fillWidth: true
                        spacing: 8
                        Label { text: "Preset"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                        AppComboBox {
                            Layout.fillWidth: true
                            model: root.presets
                            textRole: "name"
                            onActivated: function(i) { root.applyPreset(root.presets[i]) }
                        }
                    }

                    // Runtime selector + b12600+ Looped Compatibility Guard
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: rtCol.implicitHeight + 22
                        ColumnLayout {
                            id: rtCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Runtime Build"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                Label {
                                    visible: root.isLooped && root.loopMeta && root.loopMeta.min_runtime_build > 0
                                    text: "Requires ≥ b" + (root.loopMeta ? root.loopMeta.min_runtime_build : 12600)
                                    color: AppTheme.loop
                                    font.family: "monospace"
                                    font.pixelSize: AppTheme.fontSmall
                                }
                            }
                            AppComboBox {
                                Layout.fillWidth: true
                                model: root.runtimeChoices()
                                textRole: "label"
                                currentIndex: root.runtimeIndex()
                                onActivated: function(i) {
                                    var list = root.runtimeChoices()
                                    if (i >= 0 && i < list.length) root.setSetting("runtime_id", list[i].id)
                                }
                            }
                            Rectangle {
                                visible: root.runtimeTooOldForLoop
                                Layout.fillWidth: true
                                implicitHeight: warnRow.implicitHeight + 16
                                radius: AppTheme.radiusSmall
                                color: Qt.alpha(AppTheme.danger, 0.14)
                                border.color: Qt.alpha(AppTheme.danger, 0.45)
                                RowLayout {
                                    id: warnRow
                                    anchors.fill: parent
                                    anchors.margins: 8
                                    spacing: 8
                                    Label {
                                        Layout.fillWidth: true
                                        text: "Selected runtime is older than b" + (root.loopMeta ? root.loopMeta.min_runtime_build : 12600)
                                            + " and cannot load this looped architecture."
                                        color: AppTheme.danger
                                        font.pixelSize: AppTheme.fontSmall
                                        wrapMode: Text.WordWrap
                                    }
                                    AppButton {
                                        text: "Upgrade…"
                                        primary: true
                                        onClicked: { root.close(); root.openRuntimes() }
                                    }
                                }
                            }
                        }
                    }

                    // Context length with quick chips + SliderSpin
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: ctxCol.implicitHeight + 22
                        ColumnLayout {
                            id: ctxCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8
                            SliderSpin {
                                Layout.fillWidth: true
                                label: "Context Length (--ctx-size)"
                                from: 2048
                                to: root.maxCtx()
                                stepSize: 1024
                                decimals: 0
                                value: root.settings.context_length > 0 ? root.settings.context_length : 4096
                                onEdited: function(v) { root.setSetting("context_length", v) }
                            }
                            Flow {
                                Layout.fillWidth: true
                                spacing: 6
                                Repeater {
                                    model: [4096, 8192, 16384, 32768, 65536, 131072].filter(function(v) { return v <= root.maxCtx() })
                                    delegate: FilterChip {
                                        required property var modelData
                                        text: (modelData / 1024) + "K"
                                        active: root.settings.context_length === modelData
                                        onClicked: root.setSetting("context_length", modelData)
                                    }
                                }
                            }
                        }
                    }

                    // GPU Offload
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: gpuCol.implicitHeight + 22
                        ColumnLayout {
                            id: gpuCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "GPU Layer Offload (--n-gpu-layers)"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                SegmentedControl {
                                    items: [
                                        { "id": "all",    "label": "All" },
                                        { "id": "custom", "label": "Custom" },
                                        { "id": "none",   "label": "CPU" }
                                    ]
                                    currentId: root.settings.gpu_offload === "auto" ? "all" : (root.settings.gpu_offload || "all")
                                    onSelected: function(id) {
                                        root.setSetting("gpu_offload", id)
                                        if (id === "custom" && root.settings.gpu_layers <= 0)
                                            root.setSetting("gpu_layers", root.maxLayers())
                                    }
                                }
                            }
                            SliderSpin {
                                visible: root.settings.gpu_offload === "custom"
                                Layout.fillWidth: true
                                label: "Offloaded Physical Layers"
                                from: 0
                                to: root.maxLayers()
                                stepSize: 1
                                decimals: 0
                                value: root.settings.gpu_layers || 0
                                onEdited: function(v) { root.setSetting("gpu_layers", v) }
                            }

                            // Engram / PLE Table Offload (Qwen 4, Gemma 3n/4 PLE, …)
                            Rectangle {
                                visible: root.hasEngram
                                Layout.fillWidth: true
                                Layout.preferredHeight: 1
                                Layout.topMargin: 2
                                color: AppTheme.borderSubtle
                            }
                            ColumnLayout {
                                visible: root.hasEngram && root.runtimeSupportsEngram
                                Layout.fillWidth: true
                                spacing: 6
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8
                                    Label {
                                        text: "Engram Offload"
                                        color: AppTheme.text
                                        font.weight: Font.DemiBold
                                    }
                                    Tag {
                                        visible: (root.engramMeta && root.engramMeta.bytes > 0) || (root.estimate && (root.estimate.engram_bytes || 0) > 0)
                                        text: {
                                            var b = (root.engramMeta && root.engramMeta.bytes > 0)
                                                ? root.engramMeta.bytes
                                                : (root.estimate ? (root.estimate.engram_bytes || 0) : 0)
                                            var q = (root.engramMeta && root.engramMeta.quant) ? (" · " + root.engramMeta.quant) : ""
                                            return AppTheme.bytes(b) + q
                                        }
                                        tone: AppTheme.info
                                    }
                                    Item { Layout.fillWidth: true }
                                    SegmentedControl {
                                        items: [
                                            { "id": "auto", "label": "Auto" },
                                            { "id": "ram",  "label": "RAM" },
                                            { "id": "ssd",  "label": "SSD" },
                                            { "id": "gpu",  "label": "GPU" }
                                        ]
                                        currentId: {
                                            var v = root.settings.engram_offload || "auto"
                                            return (v === "ram" || v === "ssd" || v === "gpu") ? v : "auto"
                                        }
                                        onSelected: function(id) { root.setSetting("engram_offload", id) }
                                    }
                                }
                                Label {
                                    Layout.fillWidth: true
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                    color: (root.settings.engram_offload === "gpu" && root.settings.gpu_offload === "none")
                                        ? AppTheme.warning : AppTheme.textDim
                                    text: {
                                        var mode = root.settings.engram_offload || "auto"
                                        var rec = root.estimate ? (root.estimate.engram_recommended || root.estimate.engram_offload || "") : ""
                                        var rsn = root.estimate ? (root.estimate.engram_reason || "") : ""
                                        if (mode === "ssd")
                                            return "SSD (hot load) — streams Engram rows on demand via mmap with minimal RAM/VRAM."
                                        if (mode === "ram")
                                            return "RAM offload — faster lookups; keeps the Engram table resident in system RAM."
                                        if (mode === "gpu") {
                                            if (root.settings.gpu_offload === "none")
                                                return "⚠ Full GPU offload requires GPU layer offload; falls back to RAM while CPU-only is selected."
                                            return "Full on GPU — keeps the entire Engram table in VRAM for peak speed."
                                        }
                                        if (rec === "ram")
                                            return "Default: RAM offload (faster; " + (rsn || "fits available system RAM") + ")."
                                        if (rec === "ssd")
                                            return "Default: SSD hot load (" + (rsn || "system RAM cannot fit resident table") + ")."
                                        return "Default: RAM offload when system RAM can accommodate it, otherwise SSD hot load."
                                    }
                                }
                            }
                            Rectangle {
                                visible: root.hasEngram && !root.runtimeSupportsEngram
                                Layout.fillWidth: true
                                implicitHeight: engramWarnRow.implicitHeight + 14
                                radius: AppTheme.radiusSmall
                                color: Qt.alpha(AppTheme.warning, 0.12)
                                border.color: Qt.alpha(AppTheme.warning, 0.4)
                                RowLayout {
                                    id: engramWarnRow
                                    anchors.fill: parent
                                    anchors.margins: 7
                                    spacing: 8
                                    Label {
                                        Layout.fillWidth: true
                                        text: "Engram table detected — select or upgrade to a llama.cpp runtime advertising --lazy-mode to enable SSD, RAM, or GPU Engram offload."
                                        color: AppTheme.warning
                                        font.pixelSize: AppTheme.fontSmall
                                        wrapMode: Text.WordWrap
                                    }
                                    AppButton {
                                        text: "Runtimes…"
                                        flat: true
                                        onClicked: { root.close(); root.openRuntimes() }
                                    }
                                }
                            }
                        }
                    }

                    // Flash Attention + KV Cache K / V
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: kvGrid.implicitHeight + 22
                        GridLayout {
                            id: kvGrid
                            anchors.fill: parent
                            anchors.margins: 11
                            columns: 3
                            columnSpacing: 10
                            rowSpacing: 6

                            Label { text: "Flash Attention"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                            Label { text: "KV Cache K (--cache-type-k)"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                            Label { text: "KV Cache V (--cache-type-v)"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }

                            AppComboBox {
                                Layout.fillWidth: true
                                model: [{ "id": "auto", "label": "Auto" }, { "id": "on", "label": "On (Recommended)" }, { "id": "off", "label": "Off" }]
                                textRole: "label"
                                currentIndex: root.settings.flash_attention === "on" ? 1 : (root.settings.flash_attention === "off" ? 2 : 0)
                                onActivated: function(i) { root.setSetting("flash_attention", ["auto", "on", "off"][i]) }
                            }
                            AppComboBox {
                                Layout.fillWidth: true
                                readonly property var kvOpts: [
                                    { "id": "", "label": "Auto (f16)" }, { "id": "f16", "label": "f16" }, { "id": "bf16", "label": "bf16" },
                                    { "id": "q8_0", "label": "q8_0 (-47%)" }, { "id": "q5_1", "label": "q5_1" },
                                    { "id": "q4_0", "label": "q4_0 (-72%)" }, { "id": "iq4_nl", "label": "iq4_nl" }
                                ]
                                model: kvOpts
                                textRole: "label"
                                currentIndex: {
                                    for (var i = 0; i < kvOpts.length; i++) if (kvOpts[i].id === (root.settings.cache_type_k || "")) return i
                                    return 0
                                }
                                onActivated: function(i) { root.setSetting("cache_type_k", kvOpts[i].id) }
                            }
                            AppComboBox {
                                Layout.fillWidth: true
                                readonly property var kvOpts: [
                                    { "id": "", "label": "Auto (f16)" }, { "id": "f16", "label": "f16" }, { "id": "bf16", "label": "bf16" },
                                    { "id": "q8_0", "label": "q8_0 (-47%)" }, { "id": "q5_1", "label": "q5_1" },
                                    { "id": "q4_0", "label": "q4_0 (-72%)" }, { "id": "iq4_nl", "label": "iq4_nl" }
                                ]
                                model: kvOpts
                                textRole: "label"
                                currentIndex: {
                                    for (var i = 0; i < kvOpts.length; i++) if (kvOpts[i].id === (root.settings.cache_type_v || "")) return i
                                    return 0
                                }
                                onActivated: function(i) { root.setSetting("cache_type_v", kvOpts[i].id) }
                            }
                        }
                    }

                    // Built-in Multi-Token Prediction (MTP / NextN heads embedded in the model GGUF)
                    Card {
                        visible: root.hasMTP && !root.isEmbedding
                        Layout.fillWidth: true
                        implicitHeight: mtpCardCol.implicitHeight + 22
                        ColumnLayout {
                            id: mtpCardCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8
                                Label {
                                    text: "Built-in MTP (Multi-Token Prediction)"
                                    color: AppTheme.text
                                    font.weight: Font.DemiBold
                                }
                                Tag {
                                    text: root.nextnLayers > 0
                                        ? (root.nextnLayers + (root.nextnLayers === 1 ? " NextN head" : " NextN heads"))
                                        : "Fused"
                                    tone: root.builtinMTPActive ? AppTheme.success : AppTheme.info
                                }
                                Item { Layout.fillWidth: true }
                                AppSwitch {
                                    enabled: root.runtimeSupportsSpecType
                                    checked: root.builtinMTPActive
                                    onToggled: root.setBuiltinMTP(checked)
                                }
                            }

                            Label {
                                visible: root.runtimeSupportsSpecType
                                Layout.fillWidth: true
                                color: AppTheme.textDim
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                                text: {
                                    if (root.builtinMTPActive)
                                        return "Uses this model's embedded NextN heads (--spec-type draft-mtp) to draft ahead without a separate draft GGUF. Automatically pins 1 parallel slot when unset."
                                    if (root.settings.draft_model && root.settings.draft_model !== "")
                                        return "An external draft sidecar is active in Perf & Spec. Toggle on to switch back to built-in MTP."
                                    return "Off — running standard single-token decode. Toggle on to accelerate generation with the model's built-in MTP heads."
                                }
                            }

                            // Inline draft depth & confidence controls when built-in MTP is active
                            ColumnLayout {
                                visible: root.builtinMTPActive && root.runtimeSupportsSpecType
                                Layout.fillWidth: true
                                spacing: 8

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 10
                                    Label {
                                        text: "Draft tokens (--spec-draft-n-max)"
                                        color: AppTheme.textDim
                                        font.pixelSize: AppTheme.fontSmall
                                        Layout.fillWidth: true
                                    }
                                    Flow {
                                        spacing: 4
                                        Repeater {
                                            model: [2, 3, 4, 8]
                                            delegate: FilterChip {
                                                required property var modelData
                                                text: String(modelData) + (modelData === 2 ? " ★" : "")
                                                active: (root.settings.draft_max || 0) === modelData
                                                onClicked: root.setSetting("draft_max", modelData)
                                            }
                                        }
                                    }
                                    AppSpinBox {
                                        from: 1; to: 16; editable: true
                                        value: root.settings.draft_max > 0 ? root.settings.draft_max : 2
                                        onValueModified: root.setSetting("draft_max", value)
                                    }
                                }

                                SliderSpin {
                                    visible: root.runtimeSupportsDraftPMin
                                    Layout.fillWidth: true
                                    label: "Min confidence cutoff (--spec-draft-p-min, 0 = off)"
                                    hint: "Stops drafting early when candidate probability drops below this threshold (e.g. 0.80 with 4–8 draft tokens on code)."
                                    from: 0; to: 0.95; stepSize: 0.05; decimals: 2
                                    value: root.settings.draft_p_min || 0
                                    onEdited: function(v) { root.setSetting("draft_p_min", v) }
                                }

                                Label {
                                    visible: (root.settings.parallel || 0) > 1
                                    Layout.fillWidth: true
                                    text: "⚠ Parallel slots is set to " + root.settings.parallel + " — llama-server often disables MTP when --parallel > 1. Set Parallel slots to 0 (auto) or 1 in Perf & Spec."
                                    color: AppTheme.warning
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                            }

                            Rectangle {
                                visible: !root.runtimeSupportsSpecType
                                Layout.fillWidth: true
                                implicitHeight: mtpWarnRow.implicitHeight + 14
                                radius: AppTheme.radiusSmall
                                color: Qt.alpha(AppTheme.warning, 0.12)
                                border.color: Qt.alpha(AppTheme.warning, 0.4)
                                RowLayout {
                                    id: mtpWarnRow
                                    anchors.fill: parent
                                    anchors.margins: 7
                                    spacing: 8
                                    Label {
                                        Layout.fillWidth: true
                                        text: "Selected llama.cpp runtime does not advertise --spec-type; upgrade runtime to enable built-in MTP."
                                        color: AppTheme.warning
                                        font.pixelSize: AppTheme.fontSmall
                                        wrapMode: Text.WordWrap
                                    }
                                    AppButton {
                                        text: "Runtimes…"
                                        flat: true
                                        onClicked: { root.close(); root.openRuntimes() }
                                    }
                                }
                            }
                        }
                    }
                }

                // ========== TAB 2: LOOP & ARCHITECTURE ==========
                ColumnLayout {
                    visible: !root.isImageGen && root.currentTab === "loop"
                    Layout.fillWidth: true
                    spacing: 12

                    LoopStackView {
                        Layout.fillWidth: true
                        loop: root.loopMeta
                        arch: root.model ? (root.model.architecture || "") : ""
                    }

                    // Capability-gated runtime loop controls (unlocked only when runtime --help advertises them)
                    Card {
                        visible: root.isLooped
                        Layout.fillWidth: true
                        implicitHeight: loopCapCol.implicitHeight + 22
                        ColumnLayout {
                            id: loopCapCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8
                            Label { text: "Runtime Loop Controls (Capability-Gated)"; color: AppTheme.text; font.weight: Font.DemiBold }
                            Label {
                                visible: !root.runtimeSupportsNLoops && !root.runtimeSupportsEarlyExit
                                Layout.fillWidth: true
                                text: "The selected llama.cpp build executes the GGUF-declared loop count natively (no CLI override flags advertised in --help). If you install a build supporting --n-loops or --early-exit-threshold, those controls unlock automatically here."
                                color: AppTheme.textDim
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                            }
                            SliderSpin {
                                visible: root.runtimeSupportsNLoops
                                Layout.fillWidth: true
                                label: "Override Loop Passes (--n-loops, 0 = GGUF default)"
                                from: 0; to: 16; stepSize: 1; decimals: 0
                                value: root.settings.loop_count || 0
                                onEdited: function(v) { root.setSetting("loop_count", v) }
                            }
                            SliderSpin {
                                visible: root.runtimeSupportsEarlyExit
                                Layout.fillWidth: true
                                label: "Early Exit Threshold (--early-exit-threshold, 0 = off)"
                                from: 0; to: 1; stepSize: 0.05; decimals: 2
                                value: root.settings.early_exit_threshold || 0
                                onEdited: function(v) { root.setSetting("early_exit_threshold", v) }
                            }
                        }
                    }

                    // Templates, Reasoning, Multimodal & Embeddings
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: tmplCol.implicitHeight + 22
                        ColumnLayout {
                            id: tmplCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 10
                            Label { text: "Template, Reasoning & Multimodal"; color: AppTheme.text; font.weight: Font.DemiBold }

                            RowLayout {
                                visible: !root.isEmbedding
                                Layout.fillWidth: true
                                Label { text: "Jinja chat template (--jinja)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !!root.settings.jinja; onToggled: root.setSetting("jinja", checked) }
                            }
                            RowLayout {
                                visible: !root.isEmbedding && root.canPreserve
                                Layout.fillWidth: true
                                Label { text: "Preserve prior-turn reasoning (--reasoning-preserve)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !!root.settings.reasoning_preserve; onToggled: root.setSetting("reasoning_preserve", checked) }
                            }
                            RowLayout {
                                visible: root.hasProjector && !root.isEmbedding
                                Layout.fillWidth: true
                                Label { text: "Keep multimodal projector on CPU (--no-mmproj-offload)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch {
                                    enabled: !root.settings.no_mmproj
                                    checked: !!root.settings.no_mmproj_offload
                                    onToggled: root.setSetting("no_mmproj_offload", checked)
                                }
                            }
                            RowLayout {
                                visible: root.hasProjector && !root.isEmbedding
                                Layout.fillWidth: true
                                Label { text: "Skip multimodal projector / text-only (--no-mmproj)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !!root.settings.no_mmproj; onToggled: root.setSetting("no_mmproj", checked) }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Embedding / Rerank mode (--embedding)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !!root.settings.embedding; onToggled: root.setSetting("embedding", checked) }
                            }
                            FormField {
                                visible: !!root.settings.embedding
                                Layout.fillWidth: true
                                label: "Pooling"
                                argName: "--pooling"
                                AppComboBox {
                                    width: parent.width
                                    readonly property var opts: [
                                        { "id": "", "label": "Model default" }, { "id": "none", "label": "none" },
                                        { "id": "mean", "label": "mean" }, { "id": "cls", "label": "cls" },
                                        { "id": "last", "label": "last" }, { "id": "rank", "label": "rank (reranker)" }
                                    ]
                                    model: opts; textRole: "label"
                                    currentIndex: {
                                        for (var i = 0; i < opts.length; i++) if (opts[i].id === (root.settings.pooling || "")) return i
                                        return 0
                                    }
                                    onActivated: function(i) { root.setSetting("pooling", opts[i].id) }
                                }
                            }
                        }
                    }
                }

                // ========== TAB 3: PERFORMANCE & SPECULATIVE ==========
                ColumnLayout {
                    visible: !root.isImageGen && root.currentTab === "perf"
                    Layout.fillWidth: true
                    spacing: 12

                    Card {
                        Layout.fillWidth: true
                        implicitHeight: perfGrid.implicitHeight + 22
                        GridLayout {
                            id: perfGrid
                            anchors.fill: parent
                            anchors.margins: 11
                            columns: 2
                            columnSpacing: 12
                            rowSpacing: 10

                            FormField {
                                Layout.fillWidth: true
                                label: "Parallel slots"; argName: "--parallel"
                                AppSpinBox { from: 0; to: 32; editable: true; value: root.settings.parallel || 0; onValueModified: root.setSetting("parallel", value) }
                            }
                            FormField {
                                Layout.fillWidth: true
                                label: "CPU threads (0=auto)"; argName: "--threads"
                                AppSpinBox { from: 0; to: 256; editable: true; value: root.settings.threads || 0; onValueModified: root.setSetting("threads", value) }
                            }
                            FormField {
                                Layout.fillWidth: true
                                label: "Batch size (0=auto)"; argName: "--batch-size"
                                AppSpinBox { from: 0; to: 16384; stepSize: 128; editable: true; value: root.settings.batch_size || 0; onValueModified: root.setSetting("batch_size", value) }
                            }
                            FormField {
                                Layout.fillWidth: true
                                label: "Micro-batch (0=auto)"; argName: "--ubatch-size"
                                AppSpinBox { from: 0; to: 4096; stepSize: 64; editable: true; value: root.settings.ubatch_size || 0; onValueModified: root.setSetting("ubatch_size", value) }
                            }
                        }
                    }

                    // Speculative decoding
                    Card {
                        visible: !root.isEmbedding
                        Layout.fillWidth: true
                        implicitHeight: specCol.implicitHeight + 22
                        ColumnLayout {
                            id: specCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8
                            Label { text: "Speculative Decoding"; color: AppTheme.text; font.weight: Font.DemiBold }
                            RowLayout {
                                visible: root.hasMTP
                                Layout.fillWidth: true
                                spacing: 8
                                Label {
                                    text: "Built-in Multi-Token Prediction (draft-mtp)"
                                    color: AppTheme.text
                                    Layout.fillWidth: true
                                }
                                Tag {
                                    visible: root.nextnLayers > 0
                                    text: root.nextnLayers + (root.nextnLayers === 1 ? " head" : " heads")
                                    tone: root.builtinMTPActive ? AppTheme.success : AppTheme.info
                                }
                                AppSwitch {
                                    enabled: root.runtimeSupportsSpecType
                                    checked: root.builtinMTPActive
                                    onToggled: root.setBuiltinMTP(checked)
                                }
                            }
                            FormField {
                                Layout.fillWidth: true
                                label: "External draft sidecar model"; argName: "--model-draft"
                                AppComboBox {
                                    width: parent.width
                                    model: root.draftChoices()
                                    textRole: "alias"
                                    currentIndex: root.draftIndex()
                                    onActivated: function(i) {
                                        root.mtpUserTouched = true
                                        var item = root.draftChoices()[i]
                                        var path = item.primary_path || ""
                                        var next = Object.assign({}, root.settings)
                                        next.draft_model = path
                                        if (path === "") {
                                            if (next.spec_type !== "draft-mtp" || !root.hasMTP)
                                                next.spec_type = ""
                                        } else if (item.spec_type) {
                                            next.spec_type = item.spec_type
                                        } else {
                                            next.spec_type = "draft-simple"
                                        }
                                        root.settings = next
                                        root.scheduleRefresh()
                                    }
                                }
                            }
                            GridLayout {
                                visible: root.speculativeEnabled
                                Layout.fillWidth: true
                                columns: 3
                                columnSpacing: 10
                                rowSpacing: 8
                                FormField {
                                    Layout.fillWidth: true
                                    label: "Spec type"; argName: "--spec-type"
                                    AppComboBox {
                                        width: parent.width
                                        readonly property var types: ["draft-simple", "draft-mtp", "draft-eagle3", "draft-dflash", "draft-dspark", "ngram-mod", "ngram-cache"]
                                        model: types
                                        currentIndex: Math.max(0, types.indexOf(root.settings.spec_type || "draft-simple"))
                                        onActivated: function(i) {
                                            root.mtpUserTouched = true
                                            root.setSetting("spec_type", types[i])
                                        }
                                    }
                                }
                                FormField {
                                    Layout.preferredWidth: 120
                                    label: "Draft max"; argName: "--spec-draft-n-max"
                                    AppSpinBox { from: 0; to: 64; editable: true; value: root.settings.draft_max || 0; onValueModified: root.setSetting("draft_max", value) }
                                }
                                FormField {
                                    Layout.preferredWidth: 120
                                    label: "Draft min"; argName: "--spec-draft-n-min"
                                    AppSpinBox { from: 0; to: 64; editable: true; value: root.settings.draft_min || 0; onValueModified: root.setSetting("draft_min", value) }
                                }
                            }
                            SliderSpin {
                                visible: root.speculativeEnabled && root.runtimeSupportsDraftPMin
                                Layout.fillWidth: true
                                label: "Min confidence cutoff (--spec-draft-p-min, 0 = off)"
                                from: 0; to: 0.95; stepSize: 0.05; decimals: 2
                                value: root.settings.draft_p_min || 0
                                onEdited: function(v) { root.setSetting("draft_p_min", v) }
                            }
                        }
                    }

                    // MoE & Memory flags
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: moeCol.implicitHeight + 22
                        ColumnLayout {
                            id: moeCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8
                            Label { text: "MoE & Memory Mapping"; color: AppTheme.text; font.weight: Font.DemiBold }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Offload MoE experts to CPU (--cpu-moe)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !!root.settings.cpu_moe; onToggled: root.setSetting("cpu_moe", checked) }
                            }
                            Label {
                                visible: root.isLooped && (!!root.settings.cpu_moe || (root.settings.n_cpu_moe || 0) > 0)
                                Layout.fillWidth: true
                                text: "⚠ Looped MoE warning: offloading recurrent-core experts to CPU multiplies PCIe transfers per token."
                                color: AppTheme.warning
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Memory mapping (--no-mmap inverted)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !root.settings.no_mmap; onToggled: root.setSetting("no_mmap", !checked) }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Memory locking (--mlock)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !!root.settings.mlock; onToggled: root.setSetting("mlock", checked) }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Skip warmup (--no-warmup)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: !!root.settings.no_warmup; onToggled: root.setSetting("no_warmup", checked) }
                            }
                        }
                    }
                }

                // ========== TAB 4: EXPERT & LIVE CLI PREVIEW ==========
                ColumnLayout {
                    visible: !root.isImageGen && root.currentTab === "expert"
                    Layout.fillWidth: true
                    spacing: 12

                    Card {
                        Layout.fillWidth: true
                        implicitHeight: expCol.implicitHeight + 22
                        ColumnLayout {
                            id: expCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 10
                            Label { text: "Expert Overrides & Multi-GPU"; color: AppTheme.text; font.weight: Font.DemiBold }

                            GridLayout {
                                Layout.fillWidth: true
                                columns: 2
                                columnSpacing: 12
                                rowSpacing: 8
                                FormField {
                                    Layout.fillWidth: true
                                    label: "Session API Alias"; argName: "--alias"
                                    AppTextField {
                                        width: parent.width
                                        text: root.settings.alias || ""
                                        onEditingFinished: root.setSetting("alias", text.trim())
                                    }
                                }
                                FormField {
                                    Layout.fillWidth: true
                                    label: "Split Mode"; argName: "--split-mode"
                                    AppComboBox {
                                        width: parent.width
                                        readonly property var opts: [{ "id": "", "label": "Auto" }, { "id": "layer", "label": "layer" }, { "id": "row", "label": "row" }, { "id": "none", "label": "none" }]
                                        model: opts; textRole: "label"
                                        currentIndex: {
                                            for (var i = 0; i < opts.length; i++) if (opts[i].id === (root.settings.split_mode || "")) return i
                                            return 0
                                        }
                                        onActivated: function(i) { root.setSetting("split_mode", opts[i].id) }
                                    }
                                }
                                FormField {
                                    Layout.fillWidth: true
                                    label: "Tensor Split"; argName: "--tensor-split"
                                    AppTextField {
                                        width: parent.width
                                        placeholderText: "e.g. 0.5,0.5"
                                        text: root.settings.tensor_split || ""
                                        onEditingFinished: root.setSetting("tensor_split", text.trim())
                                    }
                                }
                                FormField {
                                    Layout.fillWidth: true
                                    label: "Sleep idle (sec)"; argName: "--sleep-idle-seconds"
                                    AppSpinBox { from: 0; to: 86400; editable: true; value: root.settings.sleep_idle_seconds || 0; onValueModified: root.setSetting("sleep_idle_seconds", value) }
                                }
                            }

                            FormField {
                                Layout.fillWidth: true
                                label: "Validated Raw Flags"
                                hint: "Checked against runtime --help; never executed through a shell."
                                AppTextField {
                                    width: parent.width
                                    placeholderText: "e.g. --cache-reuse 256 --kv-unified"
                                    text: root.settings.raw_args || ""
                                    onEditingFinished: root.setSetting("raw_args", text.trim())
                                }
                            }
                        }
                    }

                    // Live generated command + warnings
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: cliCol.implicitHeight + 22
                        ColumnLayout {
                            id: cliCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 8
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Generated llama-server Command"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                AppButton {
                                    text: "Copy argv"
                                    flat: true
                                    enabled: !!(root.preview && root.preview.command)
                                    onClicked: if (root.store && root.preview) root.store.copyText(root.preview.command, "Copied generated command")
                                }
                            }
                            Repeater {
                                model: (root.preview && root.preview.warnings) ? root.preview.warnings : []
                                delegate: Label {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    text: "⚠ " + String(modelData)
                                    color: AppTheme.warning
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: Math.max(60, cliEdit.implicitHeight + 16)
                                radius: AppTheme.radiusSmall
                                color: AppTheme.bg
                                border.color: AppTheme.borderSubtle
                                TextEdit {
                                    id: cliEdit
                                    anchors.fill: parent
                                    anchors.margins: 8
                                    readOnly: true
                                    selectByMouse: true
                                    wrapMode: TextEdit.WrapAnywhere
                                    color: AppTheme.textDim
                                    font.family: "monospace"
                                    font.pixelSize: AppTheme.fontSmall
                                    text: (root.preview && root.preview.command) ? root.preview.command : "Computing preview…"
                                }
                            }
                            Repeater {
                                model: (root.preview && root.preview.resolutions) ? root.preview.resolutions : []
                                delegate: RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    Label { text: modelData.setting || ""; color: AppTheme.textFaint; font.pixelSize: AppTheme.fontSmall; Layout.preferredWidth: 140 }
                                    Label { text: modelData.resolved || ""; color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall; elide: Text.ElideRight; Layout.fillWidth: true }
                                }
                            }
                        }
                    }
                }

                Label {
                    visible: !root.isImageGen && root.loadError !== ""
                    Layout.fillWidth: true
                    text: root.loadError
                    color: AppTheme.danger
                    wrapMode: Text.WordWrap
                }
            }
        }

        // ---- Sticky Footer ----
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 56
            color: AppTheme.sidebar
            Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: AppTheme.border }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                spacing: 10
                AppCheckBox {
                    visible: !root.isImageGen
                    text: "Remember on success"
                    checked: !!root.settings.save_on_success
                    onToggled: root.setSetting("save_on_success", checked)
                }
                Item { Layout.fillWidth: true }
                AppButton { text: "Cancel"; onClicked: root.close() }
                AppButton {
                    text: root.isImageGen ? "Start Diffusion Server" : "Load Model"
                    primary: true
                    enabled: root.isImageGen
                        ? !!(root.preview && root.preview.can_load === true && !root.sdFetching)
                        : !root.runtimeTooOldForLoop
                    onClicked: root.submitLoad()
                }
            }
        }
    }
}
