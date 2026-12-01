import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import ".."
import "../components"

// Studio 2.0 QuantLab Workspace: 3-column studio replacing the 1,639-line monolith.
//   Col 1: Explicit Source (Library GGUF vs Hugging Face Safetensors Convert)
//   Col 2: Recipe Builder (OpenInfer Dynamic OID, Classic llama-quantize, IMatrix)
//          with Looped Core Sensitivity Protection banner & Advanced overrides
//   Col 3: Live Forecast (size, VRAM/RAM/disk fit, KLD gates) + Checkpointed Jobs
Item {
    id: page
    property var store
    property var api
    property var events

    // Source state
    property string sourceTab: "library" // library | hf
    property string sourceId: ""
    property bool hideQ8AndBelow: true
    property string hfRepo: ""
    property var hfPreview: null
    property bool hfChecking: false
    property string hfError: ""

    // Recipe state
    property string method: "oid"        // oid | classic | imatrix
    property string quantTier: "q4"      // q5 | q4 | q3 | q2 | custom
    property string effort: "profiled"   // fast | profiled | deep
    property string customGiBText: "12.0"
    property string ftype: "Q4_K_M"
    property string runtimeId: ""
    property string outputName: ""
    property bool generateIMatrix: false
    property string imatrixId: ""
    property string calibrationPreset: "standard"
    property string calibrationPath: ""
    property bool keepIMatrix: true
    property bool unloadFirst: false
    property bool allowRequantize: false
    property bool ackRequantize: false
    property bool copyProjector: true
    property bool quantizeProjector: false
    property string projectorFType: "Q8_0"
    property bool showAdvanced: false
    property int threads: 0
    property string outputTensorType: ""
    property string tokenEmbeddingType: ""

    // Preview & catalog state
    property var types: []
    property var tools: ({})
    property var preview: null
    property var adaptivePlan: null
    property var fit: null
    property var imatrices: []
    property bool submitting: false
    property string errorText: ""

    readonly property var sourceModel: (page.store && page.sourceId !== "") ? page.store.modelById(page.sourceId) : null
    readonly property var sourceLoop: (page.store && page.sourceModel) ? page.store.loopInfo(page.sourceModel) : null
    readonly property bool isSourceLooped: {
        if (page.sourceTab === "hf") {
            var r = String(page.hfRepo || "").toLowerCase()
            var a = (page.hfPreview && page.hfPreview.architecture) ? String(page.hfPreview.architecture).toLowerCase() : ""
            return a.indexOf("loop") >= 0 || a === "ouro" || r.indexOf("inkling-2") >= 0 || r.indexOf("inkling2") >= 0 || r.indexOf("ouro") >= 0
        }
        return !!(page.sourceLoop && page.sourceLoop.is_looped)
    }

    function prefillModel(id) {
        page.sourceTab = "library"
        page.sourceId = id || ""
        var m = page.store ? page.store.modelById(id) : null
        if (m && !AppTheme.isFullPrecisionQuant(m.quantization))
            page.hideQ8AndBelow = false
        schedulePreview()
        reloadIMatrices()
    }

    function eligibleLibraryModels() {
        var list = (page.store && page.store.models) ? page.store.models : []
        return list.filter(function(m) {
            if (!m || !page.store || !page.store.isChatModel(m)) return false
            if (page.hideQ8AndBelow && !AppTheme.isFullPrecisionQuant(m.quantization)) return false
            return true
        })
    }

    function pickDefaultRuntime() {
        if (page.runtimeId !== "") return
        var rt = page.store ? page.store.preferredRuntime : null
        if (rt && rt.id) page.runtimeId = rt.id
    }

    function pickDefaultSource() {
        if (page.sourceId !== "") return
        var list = eligibleLibraryModels()
        if (list.length > 0) page.sourceId = list[0].id
    }

    function reload() {
        pickDefaultRuntime()
        pickDefaultSource()
        if (page.store) page.store.refreshQuantJobs()
        reloadIMatrices()
        schedulePreview()
    }

    function reloadIMatrices() {
        if (!page.api) return
        var q = page.sourceId !== "" ? ("?model_id=" + encodeURIComponent(page.sourceId)) : ""
        page.api.get("/api/v1/quantize/imatrices" + q, function(st, data) {
            if (st === 200) page.imatrices = (data && data.imatrices) || []
        })
    }

    function checkHFRepo() {
        var repo = String(page.hfRepo || "").trim()
        if (!repo || !page.api) return
        page.hfChecking = true
        page.hfError = ""
        page.hfPreview = null
        page.api.get("/api/v1/quantize/from-hf/preview?repo=" + encodeURIComponent(repo), function(st, data) {
            page.hfChecking = false
            if (st === 200 && data) {
                page.hfPreview = data
                if (!data.compatible && data.reason) page.hfError = data.reason
            } else {
                page.hfError = (data && (data.detail || data.error)) || ("HTTP " + st)
            }
        })
    }

    function requestBody() {
        var kind = page.sourceTab === "hf" ? "from_hf"
            : (page.method === "oid" ? "adaptive_quantize"
               : (page.method === "imatrix" ? "imatrix" : "quantize"))
        var customBytes = 0
        if (page.method === "oid" && page.quantTier === "custom") {
            var gb = parseFloat(page.customGiBText)
            if (!isNaN(gb) && gb > 0) customBytes = Math.round(gb * 1024 * 1024 * 1024)
        }
        return {
            "kind": kind,
            "runtime_id": page.runtimeId,
            "source_model_id": page.sourceTab === "library" ? page.sourceId : "",
            "hf_repo": page.sourceTab === "hf" ? String(page.hfRepo || "").trim() : "",
            "ftype": page.method === "oid" ? "" : page.ftype,
            "output_name": page.outputName.trim(),
            "threads": page.threads,
            "allow_requantize": page.allowRequantize,
            "acknowledge_requantize": page.ackRequantize || page.allowRequantize,
            "output_tensor_type": page.outputTensorType.trim(),
            "token_embedding_type": page.tokenEmbeddingType.trim(),
            "imatrix_id": page.generateIMatrix ? "" : page.imatrixId,
            "generate_imatrix": page.generateIMatrix || page.method === "imatrix",
            "calibration_preset": page.calibrationPreset,
            "calibration_path": page.calibrationPath,
            "keep_imatrix": page.keepIMatrix,
            "copy_projector": page.copyProjector && !page.quantizeProjector,
            "quantize_projector": page.quantizeProjector,
            "projector_ftype": page.projectorFType,
            "effort": page.method === "oid" ? page.effort : "",
            "quant_tier": page.method === "oid" ? page.quantTier : "",
            "target_bytes": customBytes,
            "unload_first": page.unloadFirst
        }
    }

    Timer { id: previewTimer; interval: 320; onTriggered: page.runPreview() }
    function schedulePreview() { previewTimer.restart() }

    function runPreview() {
        if (!page.api) return
        pickDefaultRuntime()
        if (page.sourceTab === "hf" || page.sourceId === "") {
            page.preview = null
            page.adaptivePlan = null
            page.fit = null
            if (page.runtimeId !== "") {
                page.api.get("/api/v1/quantize/types?runtime_id=" + encodeURIComponent(page.runtimeId), function(st, data) {
                    if (st === 200 && data) { page.types = data.types || []; page.tools = data.tools || {} }
                })
            }
            return
        }
        page.api.post("/api/v1/quantize/preview", requestBody(), function(st, data) {
            if (st !== 200 || !data) {
                page.errorText = (data && (data.detail || data.error)) || ""
                return
            }
            page.errorText = ""
            page.preview = data.preview || null
            page.adaptivePlan = data.adaptive || null
            page.types = data.types || []
            page.tools = data.tools || {}
            page.fit = (data.preview && data.preview.fit) || null
        })
    }

    function startJob() {
        if (page.submitting || !page.api) return
        page.submitting = true
        page.errorText = ""
        page.api.post("/api/v1/quantize/jobs", requestBody(), function(st, data) {
            page.submitting = false
            if (st !== 202 && st !== 200) {
                page.errorText = (data && (data.detail || data.error)) || ("HTTP " + st)
                return
            }
            if (page.store) {
                page.store.refreshQuantJobs()
                page.store.toast("Quantization job queued", "success")
            }
        })
    }

    FileDialog {
        id: calFileDialog
        title: "Choose calibration text file"
        nameFilters: ["Text files (*.txt *.md)", "All files (*)"]
        onAccepted: {
            var p = String(selectedFile).replace(/^file:\/\//, "")
            if (Qt.platform.os === "windows" && /^\/[A-Za-z]:/.test(p)) p = p.substring(1)
            page.calibrationPath = p
            page.schedulePreview()
        }
    }

    // ==================== 3-COLUMN STUDIO LAYOUT ====================
    SplitView {
        id: quantSplit
        anchors.fill: parent
        orientation: Qt.Horizontal

        handle: Rectangle {
            implicitWidth: 5
            color: SplitHandle.pressed ? AppTheme.accent
                 : SplitHandle.hovered ? Qt.alpha(AppTheme.accent, 0.35) : "transparent"
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 1
                height: parent.height
                color: SplitHandle.hovered || SplitHandle.pressed ? AppTheme.accent : AppTheme.border
            }
        }

        // -------- COL 1: EXPLICIT SOURCE SELECTION --------
        Rectangle {
            SplitView.preferredWidth: Math.max(240, Math.min(290, Math.round(page.width * 0.24)))
            SplitView.minimumWidth: 220
            SplitView.maximumWidth: 360
            SplitView.fillHeight: true
            clip: true
            color: AppTheme.sidebar

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 14
                spacing: 10

                Label { text: "1. Source"; color: AppTheme.text; font.pixelSize: AppTheme.fontTitle; font.weight: Font.DemiBold }

                SegmentedControl {
                    Layout.fillWidth: true
                    items: [
                        { "id": "library", "label": "Library GGUF" },
                        { "id": "hf",      "label": "HF Convert" }
                    ]
                    currentId: page.sourceTab
                    onSelected: function(id) { page.sourceTab = id; page.schedulePreview() }
                }

                // Library GGUF source list
                ColumnLayout {
                    visible: page.sourceTab === "library"
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    AppCheckBox {
                        Layout.fillWidth: true
                        text: "Hide Q8 & below (show full-precision)"
                        checked: page.hideQ8AndBelow
                        onToggled: { page.hideQ8AndBelow = checked; page.pickDefaultSource() }
                    }

                    ListView {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        spacing: 6
                        model: page.eligibleLibraryModels()
                        boundsBehavior: Flickable.StopAtBounds
                        ScrollBar.vertical: ScrollBar {}

                        EmptyState {
                            visible: parent.count === 0
                            anchors.centerIn: parent
                            width: Math.max(160, parent.width - 16)
                            icon: "▣"
                            title: "No full-precision GGUFs"
                            hint: "Uncheck the filter above to requantize, or use HF Convert to convert BF16 safetensors."
                        }

                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool selected: page.sourceId === modelData.id
                            readonly property bool looped: !!(page.store && page.store.isLoopedModel(modelData))
                            width: ListView.view.width
                            implicitHeight: srcCol.implicitHeight + 16
                            radius: AppTheme.radiusSmall
                            color: selected ? AppTheme.surfaceSelected : (sHover.hovered ? AppTheme.surfaceHover : AppTheme.surface)
                            border.color: selected ? AppTheme.accent : AppTheme.border
                            HoverHandler { id: sHover }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: { page.sourceId = modelData.id; page.schedulePreview(); page.reloadIMatrices() }
                            }
                            ColumnLayout {
                                id: srcCol
                                anchors.fill: parent
                                anchors.margins: 8
                                spacing: 3
                                Label {
                                    text: modelData.alias || modelData.id
                                    color: AppTheme.text
                                    font.weight: selected ? Font.DemiBold : Font.Normal
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                                RowLayout {
                                    Layout.fillWidth: true
                                    Label {
                                        text: (modelData.quantization || "GGUF") + " · " + AppTheme.bytes(modelData.size_bytes)
                                        color: AppTheme.textFaint
                                        font.family: "monospace"
                                        font.pixelSize: AppTheme.fontSmall
                                    }
                                    Item { Layout.fillWidth: true }
                                    Tag { visible: looped; text: "Looped"; tone: AppTheme.loop }
                                }
                            }
                        }
                    }
                }

                // HF Safetensors Convert source
                ColumnLayout {
                    visible: page.sourceTab === "hf"
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 10

                    FormField {
                        Layout.fillWidth: true
                        label: "Hugging Face Repo"
                        hint: "BF16/F16/F32 safetensors converted to GGUF, then quantized."
                        AppTextField {
                            width: parent.width
                            placeholderText: "author/model-name"
                            text: page.hfRepo
                            onTextChanged: page.hfRepo = text
                            onAccepted: page.checkHFRepo()
                        }
                    }
                    AppButton {
                        text: page.hfChecking ? "Probing repo…" : "Probe Safetensors Repo"
                        primary: true
                        enabled: page.hfRepo.trim() !== "" && !page.hfChecking
                        onClicked: page.checkHFRepo()
                    }
                    Card {
                        visible: page.hfPreview !== null
                        Layout.fillWidth: true
                        implicitHeight: hfpCol.implicitHeight + 18
                        ColumnLayout {
                            id: hfpCol
                            anchors.fill: parent
                            anchors.margins: 9
                            spacing: 4
                            Label {
                                text: page.hfPreview && page.hfPreview.compatible ? "✓ Convertible Safetensors" : "✗ Not convertible"
                                color: page.hfPreview && page.hfPreview.compatible ? AppTheme.success : AppTheme.danger
                                font.weight: Font.DemiBold
                            }
                            Label {
                                visible: !!(page.hfPreview && page.hfPreview.architecture)
                                text: "Arch: " + (page.hfPreview ? page.hfPreview.architecture : "") + " · " + (page.hfPreview ? (page.hfPreview.dtype || "") : "")
                                color: AppTheme.textDim
                                font.family: "monospace"
                                font.pixelSize: AppTheme.fontSmall
                            }
                            Label {
                                visible: !!(page.hfPreview && page.hfPreview.gguf_bytes > 0)
                                text: "Est GGUF: " + AppTheme.bytes(page.hfPreview ? page.hfPreview.gguf_bytes : 0)
                                color: AppTheme.textFaint
                                font.family: "monospace"
                                font.pixelSize: AppTheme.fontSmall
                            }
                        }
                    }
                    Label {
                        visible: page.hfError !== ""
                        Layout.fillWidth: true
                        text: page.hfError
                        color: AppTheme.danger
                        font.pixelSize: AppTheme.fontSmall
                        wrapMode: Text.WordWrap
                    }
                    Item { Layout.fillHeight: true }
                }
            }
        }

        // -------- COL 2: RECIPE BUILDER --------
        Flickable {
            SplitView.fillWidth: true
            SplitView.minimumWidth: 340
            SplitView.fillHeight: true
            contentWidth: width
            contentHeight: recCol.implicitHeight + 32
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            ColumnLayout {
                id: recCol
                x: 16; y: 16
                width: parent.width - 32
                spacing: 14

                RowLayout {
                    Layout.fillWidth: true
                    Label { text: "2. Recipe"; color: AppTheme.text; font.pixelSize: AppTheme.fontTitle; font.weight: Font.DemiBold; Layout.fillWidth: true }
                    SegmentedControl {
                        items: [
                            { "id": "oid",     "label": "OpenInfer Dynamic" },
                            { "id": "classic", "label": "Classic" },
                            { "id": "imatrix", "label": "IMatrix" }
                        ]
                        currentId: page.method
                        onSelected: function(id) { page.method = id; page.schedulePreview() }
                    }
                }

                // ---- OpenInfer Dynamic (OID) ----
                ColumnLayout {
                    visible: page.method === "oid"
                    Layout.fillWidth: true
                    spacing: 12

                    Label { text: "Compression Tier"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall; font.weight: Font.DemiBold }
                    GridLayout {
                        Layout.fillWidth: true
                        columns: recCol.width >= 420 ? 2 : 1
                        columnSpacing: 8
                        rowSpacing: 8
                        Repeater {
                            model: [
                                { "id": "q5", "title": "OID-Q5_K_XL", "bpw": "~5.5 bpw", "desc": "Highest fidelity · KLD mean ≤ 0.15" },
                                { "id": "q4", "title": "OID-Q4_K_XL", "bpw": "~4.5 bpw", "desc": "Balanced default · KLD mean ≤ 0.40" },
                                { "id": "q3", "title": "OID-Q3_K_XL", "bpw": "~3.5 bpw", "desc": "Compact · KLD mean ≤ 2.00" },
                                { "id": "q2", "title": "OID-Q2_K_XL", "bpw": "~2.5 bpw", "desc": "Smallest · cliff-protected dense FFN" }
                            ]
                            delegate: Rectangle {
                                required property var modelData
                                readonly property bool sel: page.quantTier === modelData.id
                                Layout.fillWidth: true
                                implicitHeight: tierCol.implicitHeight + 18
                                radius: AppTheme.radiusSmall
                                color: sel ? AppTheme.surfaceSelected : (tHover.hovered ? AppTheme.surfaceHover : AppTheme.surface)
                                border.color: sel ? AppTheme.accent : AppTheme.border
                                HoverHandler { id: tHover }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: { page.quantTier = modelData.id; page.schedulePreview() }
                                }
                                ColumnLayout {
                                    id: tierCol
                                    anchors.fill: parent
                                    anchors.margins: 9
                                    spacing: 2
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Label { text: modelData.title; color: AppTheme.text; font.weight: Font.DemiBold }
                                        Item { Layout.fillWidth: true }
                                        Label { text: modelData.bpw; color: AppTheme.accent; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    }
                                    Label { text: modelData.desc; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                                }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        FilterChip { text: "Custom Target Size (GiB)"; active: page.quantTier === "custom"; onClicked: { page.quantTier = "custom"; page.schedulePreview() } }
                        AppTextField {
                            visible: page.quantTier === "custom"
                            Layout.preferredWidth: 110
                            text: page.customGiBText
                            onEditingFinished: { page.customGiBText = text; page.schedulePreview() }
                        }
                        Item { Layout.fillWidth: true }
                    }

                    Label { text: "Optimization Effort"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall; font.weight: Font.DemiBold }
                    Flow {
                        Layout.fillWidth: true
                        spacing: 8
                        Repeater {
                            model: [
                                { "id": "fast",     "label": "Fast (2-chunk gate)" },
                                { "id": "profiled", "label": "Profiled (Role probes)" },
                                { "id": "deep",     "label": "Deep (Full probes)" }
                            ]
                            delegate: FilterChip {
                                required property var modelData
                                text: modelData.label
                                active: page.effort === modelData.id
                                onClicked: { page.effort = modelData.id; page.schedulePreview() }
                            }
                        }
                    }

                    // Looped Core Sensitivity Protection card
                    Rectangle {
                        visible: page.isSourceLooped
                        Layout.fillWidth: true
                        implicitHeight: lpCol.implicitHeight + 20
                        radius: AppTheme.radius
                        color: Qt.alpha(AppTheme.loop, 0.10)
                        border.color: Qt.alpha(AppTheme.loop, 0.48)
                        ColumnLayout {
                            id: lpCol
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                AppIcon { name: "loop"; size: 15; color: AppTheme.loop }
                                Label {
                                    text: "Looped Core Sensitivity Protection Active"
                                    color: AppTheme.loop
                                    font.weight: Font.DemiBold
                                    Layout.fillWidth: true
                                }
                                Tag { text: "OID Auto"; tone: AppTheme.loop }
                            }
                            Label {
                                Layout.fillWidth: true
                                text: "QuantLab automatically pins loop_gate and sconv tensors to high fidelity and weights looped-core layers higher in the rate-distortion solver so quantization noise does not compound across recurrent passes."
                                color: AppTheme.textDim
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                            }
                        }
                    }
                }

                // ---- Classic llama-quantize / IMatrix ----
                Card {
                    visible: page.method !== "oid"
                    Layout.fillWidth: true
                    implicitHeight: clsCol.implicitHeight + 22
                    ColumnLayout {
                        id: clsCol
                        anchors.fill: parent
                        anchors.margins: 11
                        spacing: 10

                        FormField {
                            visible: page.method === "classic"
                            Layout.fillWidth: true
                            label: "Target Quantization Type"
                            AppComboBox {
                                width: parent.width
                                readonly property var fts: page.types.length > 0
                                    ? page.types.map(function(t) { return t.name || t })
                                    : ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "IQ4_XS", "IQ3_S", "Q3_K_M", "Q2_K"]
                                model: fts
                                currentIndex: Math.max(0, fts.indexOf(page.ftype))
                                onActivated: function(i) { page.ftype = fts[i]; page.schedulePreview() }
                            }
                        }

                        RowLayout {
                            visible: page.method === "classic"
                            Layout.fillWidth: true
                            Label { text: "Generate fresh importance matrix (imatrix)"; color: AppTheme.text; Layout.fillWidth: true }
                            AppSwitch { checked: page.generateIMatrix; onToggled: { page.generateIMatrix = checked; page.schedulePreview() } }
                        }

                        FormField {
                            visible: page.method === "imatrix" || page.generateIMatrix
                            Layout.fillWidth: true
                            label: "Calibration Preset"
                            RowLayout {
                                spacing: 6
                                Repeater {
                                    model: ["quick", "standard", "thorough", "research"]
                                    delegate: FilterChip {
                                        required property string modelData
                                        text: modelData
                                        active: page.calibrationPreset === modelData
                                        onClicked: { page.calibrationPreset = modelData; page.schedulePreview() }
                                    }
                                }
                                AppButton { text: page.calibrationPath ? AppTheme.baseName(page.calibrationPath) : "Custom file…"; flat: true; onClicked: calFileDialog.open() }
                            }
                        }
                    }
                }

                // ---- Shared Options & Collapsible Advanced ----
                Card {
                    Layout.fillWidth: true
                    implicitHeight: optCol.implicitHeight + 22
                    ColumnLayout {
                        id: optCol
                        anchors.fill: parent
                        anchors.margins: 11
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "Unload active models first (free VRAM for probes/imatrix)"; color: AppTheme.text; Layout.fillWidth: true; wrapMode: Text.WordWrap }
                            AppSwitch { checked: page.unloadFirst; onToggled: page.unloadFirst = checked }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            AppButton {
                                text: (page.showAdvanced ? "▾" : "▸") + " Advanced options (output name, tensor overrides, requantize)"
                                flat: true
                                onClicked: page.showAdvanced = !page.showAdvanced
                            }
                        }

                        ColumnLayout {
                            visible: page.showAdvanced
                            Layout.fillWidth: true
                            spacing: 8
                            FormField {
                                Layout.fillWidth: true
                                label: "Custom output filename (optional)"
                                AppTextField { width: parent.width; text: page.outputName; onEditingFinished: page.outputName = text }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8
                                FormField {
                                    Layout.fillWidth: true
                                    label: "Output tensor type"
                                    AppTextField { width: parent.width; placeholderText: "e.g. Q6_K"; text: page.outputTensorType; onEditingFinished: { page.outputTensorType = text; page.schedulePreview() } }
                                }
                                FormField {
                                    Layout.fillWidth: true
                                    label: "Token embedding type"
                                    AppTextField { width: parent.width; placeholderText: "e.g. Q6_K"; text: page.tokenEmbeddingType; onEditingFinished: { page.tokenEmbeddingType = text; page.schedulePreview() } }
                                }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Allow requantizing an already-quantized GGUF"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: page.allowRequantize; onToggled: { page.allowRequantize = checked; page.ackRequantize = checked; page.schedulePreview() } }
                            }
                        }
                    }
                }
            }
        }

        // -------- COL 3: FORECAST & CHECKPOINTED JOBS --------
        Rectangle {
            SplitView.preferredWidth: Math.max(270, Math.min(340, Math.round(page.width * 0.28)))
            SplitView.minimumWidth: 240
            SplitView.maximumWidth: 420
            SplitView.fillHeight: true
            clip: true
            color: AppTheme.sidebar

            Flickable {
                anchors.fill: parent
                contentWidth: width
                contentHeight: rightCol.implicitHeight + 32
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}

                ColumnLayout {
                    id: rightCol
                    x: 14; y: 14
                    width: parent.width - 28
                    spacing: 12

                    Label { text: "3. Forecast & Jobs"; color: AppTheme.text; font.pixelSize: AppTheme.fontTitle; font.weight: Font.DemiBold }

                    // Live Forecast Card
                    Card {
                        Layout.fillWidth: true
                        implicitHeight: fcCol.implicitHeight + 22
                        ColumnLayout {
                            id: fcCol
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Estimated Output"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                                Item { Layout.fillWidth: true }
                                Label {
                                    text: page.preview && page.preview.estimated_bytes
                                        ? AppTheme.bytes(page.preview.estimated_bytes)
                                        : (page.adaptivePlan && page.adaptivePlan.estimated_bytes ? AppTheme.bytes(page.adaptivePlan.estimated_bytes) : "—")
                                    color: AppTheme.accent
                                    font.family: "monospace"
                                    font.weight: Font.DemiBold
                                }
                            }
                            RowLayout {
                                visible: page.fit !== null
                                Layout.fillWidth: true
                                Label { text: "Disk / Memory Fit"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                                Item { Layout.fillWidth: true }
                                Tag {
                                    text: (page.fit && page.fit.disk_ok !== false) ? "Disk OK ✓" : "Low disk space"
                                    tone: (page.fit && page.fit.disk_ok !== false) ? AppTheme.success : AppTheme.danger
                                }
                            }
                            Repeater {
                                model: (page.preview && page.preview.warnings) ? page.preview.warnings : []
                                delegate: Label {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    text: "⚠ " + String(modelData)
                                    color: AppTheme.warning
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                            }
                            Label {
                                visible: page.errorText !== ""
                                Layout.fillWidth: true
                                text: page.errorText
                                color: AppTheme.danger
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                            }
                            AppButton {
                                Layout.fillWidth: true
                                Layout.topMargin: 4
                                text: page.submitting ? "Queueing…" : "Start Quantization Job"
                                primary: true
                                enabled: !page.submitting && ((page.sourceTab === "library" && page.sourceId !== "")
                                    || (page.sourceTab === "hf" && page.hfPreview && page.hfPreview.compatible))
                                onClicked: page.startJob()
                            }
                        }
                    }

                    // Active & Recent Jobs
                    RowLayout {
                        Layout.fillWidth: true
                        Label { text: "JOBS"; color: AppTheme.textFaint; font.pixelSize: AppTheme.fontSmall; font.weight: Font.DemiBold; font.letterSpacing: 1; Layout.fillWidth: true }
                        AppButton {
                            text: "Clear history"
                            flat: true
                            onClicked: page.api.post("/api/v1/quantize/jobs/clear-history", {}, function() {
                                if (page.store) page.store.refreshQuantJobs()
                            })
                        }
                    }

                    Repeater {
                        model: (page.store && page.store.quantJobs) ? page.store.quantJobs : []
                        delegate: Card {
                            required property var modelData
                            readonly property var live: (page.store && page.store.liveQuantProgress)
                                ? page.store.liveQuantProgress[modelData.id] : null
                            readonly property real pct: live && typeof live.progress === "number"
                                ? live.progress
                                : (modelData.progress_total > 0 ? modelData.progress_current / modelData.progress_total : (modelData.state === "complete" ? 1 : 0))
                            Layout.fillWidth: true
                            implicitHeight: jobCol.implicitHeight + 18

                            ColumnLayout {
                                id: jobCol
                                anchors.fill: parent
                                anchors.margins: 9
                                spacing: 5

                                RowLayout {
                                    Layout.fillWidth: true
                                    StatusDot { state: modelData.state }
                                    Label {
                                        text: modelData.output_name || modelData.ftype || modelData.kind || "Job"
                                        color: AppTheme.text
                                        font.weight: Font.DemiBold
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Tag { text: modelData.state || ""; tone: AppTheme.stateColor(modelData.state) }
                                }
                                AppProgressBar {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 6
                                    from: 0; to: 1
                                    value: Math.max(0, Math.min(1, pct))
                                }
                                Label {
                                    Layout.fillWidth: true
                                    text: (live && live.message) ? live.message : (modelData.progress_message || modelData.error || modelData.kind || "")
                                    color: modelData.error ? AppTheme.danger : AppTheme.textDim
                                    font.pixelSize: AppTheme.fontSmall
                                    elide: Text.ElideRight
                                }
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 4
                                    Item { Layout.fillWidth: true }
                                    AppButton {
                                        visible: modelData.state === "running" || modelData.state === "queued"
                                        text: "Pause"; flat: true
                                        onClicked: page.api.post("/api/v1/quantize/jobs/" + modelData.id + "/pause", {}, function() { page.store.refreshQuantJobs() })
                                    }
                                    AppButton {
                                        visible: modelData.state === "paused"
                                        text: "Resume"; flat: true
                                        onClicked: page.api.post("/api/v1/quantize/jobs/" + modelData.id + "/resume", {}, function() { page.store.refreshQuantJobs() })
                                    }
                                    AppButton {
                                        visible: modelData.state === "running" || modelData.state === "queued" || modelData.state === "paused"
                                        text: "Cancel"; danger: true
                                        onClicked: page.api.post("/api/v1/quantize/jobs/" + modelData.id + "/cancel", {}, function() { page.store.refreshQuantJobs() })
                                    }
                                    AppButton {
                                        visible: modelData.state === "complete" || modelData.state === "failed" || modelData.state === "canceled"
                                        text: "Delete"; flat: true
                                        onClicked: page.api.del("/api/v1/quantize/jobs/" + modelData.id, function() { page.store.refreshQuantJobs() })
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Component.onCompleted: reload()
}
