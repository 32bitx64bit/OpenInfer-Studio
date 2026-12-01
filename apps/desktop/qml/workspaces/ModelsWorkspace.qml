import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import ".."
import "../components"

// Studio 2.0 Unified Models Workspace:
//   - "My Library": clean filterable catalog powered by Go's ui_summary DTO
//     (zero filename regexes!), Quick Load, Configure (Load Studio), Console,
//     Diagnostics, Quantize, Rename, Favorite, and 2-phase Delete.
//   - "Hugging Face Hub": split-pane search + inline DownloadPlanPicker (no modal!),
//     direct URL/repo paste, and Looped / Vision / Audio / MTP / Diffusion tags.
Item {
    id: page
    property var store
    property var api
    property var events
    property string mode: "library" // library | hub

    signal configureModel(string modelId)
    signal openConsole(string modelId)
    signal openFailure(string modelId)
    signal quantizeModel(string modelId)
    signal openImageStudio(string modelId)

    // Library state
    property string libFilter: "all" // all | chat | looped | media | utility
    property string libSearch: ""

    // Hugging Face Hub state
    property var hubResults: []
    property bool hubSearching: false
    property string hubError: ""
    property string hubSort: "downloads"
    property var hubDetail: null
    property var hubPlan: null
    property string hubDetailMTP: ""
    property string hubDetailDraft: ""
    property string hubDetailEmbedding: ""
    property string hubDetailDiffusion: ""
    property string hubDetailLooped: ""
    property bool hubDetailLoading: false
    property bool hubCardOpen: false

    function filteredLibrary() {
        var list = (page.store && page.store.models) ? page.store.models : []
        var q = String(page.libSearch || "").trim().toLowerCase()
        return list.filter(function(m) {
            if (!m) return false
            var k = page.store ? page.store.modelKind(m) : "chat"
            if (page.libFilter === "chat" && k !== "chat" && k !== "block_diffusion") return false
            if (page.libFilter === "looped" && !(page.store && page.store.isLoopedModel(m))) return false
            if (page.libFilter === "media" && k !== "diffusion_image" && k !== "diffusion_video") return false
            if (page.libFilter === "utility" && k !== "speculative_draft" && k !== "embedding" && k !== "reranker") return false
            if (q !== "") {
                var hay = ((m.alias || "") + " " + (m.architecture || "") + " " + (m.quantization || "")
                    + " " + (m.source_repo || "") + " " + (page.store ? page.store.modelBadges(m).join(" ") : "")).toLowerCase()
                if (hay.indexOf(q) < 0) return false
            }
            return true
        })
    }

    // ---- HF Hub search & repo plan ----
    function repoRef(text) {
        var t = String(text || "").trim()
        if (t === "" || /\s/.test(t)) return ""
        var m = t.match(/^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([A-Za-z0-9][\w.-]*)\/([A-Za-z0-9][\w.-]*)(?:[\/?#].*)?$/i)
        if (m) return m[1] + "/" + m[2]
        m = t.match(/^([A-Za-z0-9][\w.-]*)\/([A-Za-z0-9][\w.-]*)$/)
        return m ? m[1] + "/" + m[2] : ""
    }

    function searchHub() {
        if (!page.api) return
        page.hubSearching = true
        page.hubError = ""
        var text = hubSearchField.text
        var ref = repoRef(text)
        var pasted = ref !== "" && /^(https?:\/\/|www\.|huggingface\.co|hf\.co)/i.test(text.trim())
        if (pasted) openHubRepo(ref)
        var q = encodeURIComponent(text)
        page.api.get("/api/v1/hf/search?q=" + q + "&sort=" + page.hubSort + "&limit=40&kind=all", function(st, data) {
            page.hubSearching = false
            if (st === 200) {
                page.hubResults = (data && data.results) || []
                if (ref !== "" && !pasted && page.hubResults.length > 0
                        && String(page.hubResults[0].id).toLowerCase() === ref.toLowerCase())
                    openHubRepo(page.hubResults[0].id)
            } else if (!pasted) {
                page.hubError = (data && (data.detail || data.error)) || ("HTTP " + st)
            }
        })
    }

    function openHubRepo(repoId) {
        if (!repoId || !page.api) return
        page.hubDetailLoading = true
        page.hubDetail = null
        page.hubPlan = null
        page.hubCardOpen = false
        page.hubDetailMTP = ""
        page.hubDetailDraft = ""
        page.hubDetailEmbedding = ""
        page.hubDetailDiffusion = ""
        page.hubDetailLooped = ""
        page.api.get("/api/v1/hf/repo/" + repoId, function(st, data) {
            page.hubDetailLoading = false
            if (st === 200 && data) {
                page.hubDetail = data.repo
                page.hubDetailMTP = data.mtp || ""
                page.hubDetailDraft = data.draft || ""
                page.hubDetailEmbedding = data.embedding || ""
                page.hubDetailDiffusion = data.diffusion || ""
                page.hubDetailLooped = data.looped || ""
                page.hubPlan = data.plan || { "kind": "", "components": [], "notes": [] }
            } else {
                page.hubError = (data && (data.detail || data.error)) || ("HTTP " + st)
            }
        })
    }

    function downloadPlan(req) {
        if (!page.hubDetail || !req.files || req.files.length === 0) return
        var name = page.hubDetail.id
        var label = req.summary ? (name + " · " + req.summary) : name
        page.api.post("/api/v1/downloads", {
            "kind": "model", "label": label, "repo": name,
            "group": req.group, "plan": req.plan,
            "diffusion": page.hubDetailDiffusion, "files": req.files
        }, function(st, data) {
            if (st !== 201) {
                page.hubError = (data && (data.detail || data.error)) || "Download failed"
            } else if (page.store) {
                page.store.refreshDownloads()
                page.store.toast("Queued download: " + label, "success")
            }
        })
    }

    // ---- Local import / rename / 2-phase delete dialogs ----
    FileDialog {
        id: importDialog
        title: "Import local GGUF model"
        nameFilters: ["GGUF models (*.gguf)", "All files (*)"]
        onAccepted: {
            var p = String(selectedFile).replace(/^file:\/\//, "")
            if (Qt.platform.os === "windows" && /^\/[A-Za-z]:/.test(p)) p = p.substring(1)
            page.api.post("/api/v1/models/import", { "path": p }, function(st, data) {
                if (st === 201 || st === 200) {
                    if (page.store) {
                        page.store.refreshModels()
                        page.store.toast("Imported " + AppTheme.baseName(p), "success")
                    }
                } else if (page.store) {
                    page.store.toast((data && (data.detail || data.error)) || "Import failed", "error")
                }
            })
        }
    }

    AppDialog {
        id: renameDialog
        property var targetModel: null
        title: "Rename library model"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: 380
        standardButtons: Dialog.Save | Dialog.Cancel
        AppTextField {
            id: renameField
            width: renameDialog.availableWidth
            text: renameDialog.targetModel ? (renameDialog.targetModel.alias || "") : ""
        }
        onAccepted: if (targetModel && renameField.text.trim() !== "") {
            page.api.patch("/api/v1/models/" + targetModel.id, { "alias": renameField.text.trim() }, function(st) {
                if (st === 200 && page.store) {
                    page.store.refreshModels()
                    page.store.toast("Renamed model", "success")
                }
            })
        }
    }

    AppDialog {
        id: deleteDialog
        property var targetModel: null
        property var paths: []
        title: "Remove model"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: 460
        standardButtons: Dialog.Cancel
        ColumnLayout {
            width: deleteDialog.availableWidth
            spacing: 10
            Label {
                Layout.fillWidth: true
                text: deleteDialog.targetModel
                    ? ("Remove \"" + (deleteDialog.targetModel.alias || deleteDialog.targetModel.id) + "\" from your library?")
                    : ""
                color: AppTheme.text
                wrapMode: Text.WordWrap
            }
            AppCheckBox {
                id: deleteFilesCheck
                text: "Also delete files on disk (" + deleteDialog.paths.length + " file" + (deleteDialog.paths.length === 1 ? "" : "s") + ")"
                checked: false
            }
            RowLayout {
                Layout.fillWidth: true
                Item { Layout.fillWidth: true }
                AppButton {
                    text: deleteFilesCheck.checked ? "Delete from disk" : "Remove from library"
                    danger: true
                    onClicked: {
                        if (!deleteDialog.targetModel) return
                        var q = "?confirmed=1" + (deleteFilesCheck.checked ? "&delete_files=1" : "")
                        page.api.del("/api/v1/models/" + deleteDialog.targetModel.id + q, function(st, data) {
                            deleteDialog.close()
                            if (st === 200 && page.store) {
                                page.store.refreshModels()
                                page.store.toast("Removed model", "info")
                            } else if (page.store) {
                                page.store.toast((data && (data.detail || data.error)) || "Delete failed", "error")
                            }
                        })
                    }
                }
            }
        }
    }

    function requestDelete(m) {
        if (!m || !page.api) return
        page.api.del("/api/v1/models/" + m.id, function(st, data) {
            if (st === 200) {
                deleteDialog.targetModel = m
                deleteDialog.paths = (data && data.paths) || m.files || []
                deleteFilesCheck.checked = false
                deleteDialog.open()
            }
        })
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ---- Top Subheader: Library | Hugging Face Hub ----
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 50
            color: AppTheme.content
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.borderSubtle }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16; anchors.rightMargin: 16
                spacing: 10

                SegmentedControl {
                    items: [
                        { "id": "library", "label": "My Library (" + ((page.store && page.store.models) ? page.store.models.length : 0) + ")" },
                        { "id": "hub",     "label": "Hugging Face Hub" }
                    ]
                    currentId: page.mode
                    onSelected: function(id) {
                        page.mode = id
                        if (id === "hub" && page.hubResults.length === 0) page.searchHub()
                    }
                }

                Item { Layout.fillWidth: true }

                AppButton {
                    visible: page.mode === "library"
                    text: (page.store && page.store.scanningLibrary) ? "Scanning…" : "Rescan"
                    enabled: !(page.store && page.store.scanningLibrary)
                    onClicked: if (page.store) page.store.scanModels()
                }
                AppButton {
                    visible: page.mode === "library"
                    text: "+ Import GGUF"
                    primary: true
                    onClicked: importDialog.open()
                }
            }
        }

        // ==================== MODE 1: MY LIBRARY ====================
        ColumnLayout {
            visible: page.mode === "library"
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 16
            spacing: 12

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Flow {
                    Layout.fillWidth: true
                    spacing: 6
                    FilterChip { text: "All"; active: page.libFilter === "all"; onClicked: page.libFilter = "all" }
                    FilterChip { text: "Chat LLMs"; active: page.libFilter === "chat"; onClicked: page.libFilter = "chat" }
                    FilterChip { text: "Looped"; active: page.libFilter === "looped"; tone: AppTheme.loop; onClicked: page.libFilter = "looped" }
                    FilterChip { text: "Image & Video"; active: page.libFilter === "media"; onClicked: page.libFilter = "media" }
                    FilterChip { text: "Drafts & Embed"; active: page.libFilter === "utility"; onClicked: page.libFilter = "utility" }
                }
                SearchField {
                    Layout.preferredWidth: Math.min(260, Math.max(160, Math.round(page.width * 0.24)))
                    Layout.minimumWidth: 150
                    placeholderText: "Filter name, arch, quant…"
                    onTextChanged: page.libSearch = text
                }
            }

            ListView {
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                spacing: 8
                model: page.filteredLibrary()
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}

                EmptyState {
                    visible: parent.count === 0
                    anchors.centerIn: parent
                    icon: "▦"
                    title: page.libSearch !== "" || page.libFilter !== "all" ? "No matching models" : "Your library is empty"
                    hint: page.libSearch !== "" || page.libFilter !== "all"
                        ? "Try clearing filters or search terms."
                        : "Browse Hugging Face Hub to download GGUFs (including Looped models) or import a local file."
                    actionText: "Open Hugging Face Hub"
                    onActionTriggered: { page.mode = "hub"; if (page.hubResults.length === 0) page.searchHub() }
                }

                delegate: Card {
                    required property var modelData
                    readonly property string st: page.store ? page.store.instanceState(modelData.id) : ""
                    readonly property bool isLive: st === "ready" || st === "busy" || st === "loading" || st === "starting"
                    readonly property bool isFailed: st === "failed" || st === "crashed"
                    readonly property bool isImg: page.store ? page.store.isImageGenModel(modelData) : false
                    readonly property bool isChat: page.store ? page.store.isChatModel(modelData) : false
                    readonly property var act: (page.store && page.store.liveActivity) ? page.store.liveActivity[modelData.id] : null

                    width: ListView.view.width
                    implicitHeight: rowBody.implicitHeight + 24

                    GridLayout {
                        id: rowBody
                        anchors.fill: parent
                        anchors.margins: 12
                        columns: width >= 820 ? 2 : 1
                        columnSpacing: 12
                        rowSpacing: 8

                        // Left: Favorite star + info + Go-computed badges
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 220
                            spacing: 10

                            AppButton {
                                text: modelData.favorite ? "★" : "☆"
                                flat: true
                                onClicked: page.api.patch("/api/v1/models/" + modelData.id, { "favorite": !modelData.favorite }, function() {
                                    if (page.store) page.store.refreshModels()
                                })
                            }

                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 6

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8
                                    StatusDot { state: st }
                                    Label {
                                        text: modelData.alias || modelData.id
                                        color: AppTheme.text
                                        font.pixelSize: AppTheme.fontBody + 1
                                        font.weight: Font.DemiBold
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Label {
                                        text: (modelData.architecture || "") + " · " + AppTheme.bytes(modelData.size_bytes)
                                        color: AppTheme.textFaint
                                        font.family: "monospace"
                                        font.pixelSize: AppTheme.fontSmall
                                    }
                                }

                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Repeater {
                                        model: page.store ? page.store.modelBadges(modelData) : []
                                        delegate: Tag {
                                            required property string modelData
                                            text: modelData
                                            tone: AppTheme.badgeTone(modelData)
                                        }
                                    }
                                    Tag {
                                        visible: isLive
                                        text: (act && act.busy) ? (st + " · " + AppTheme.tokensPerSec(act.tokens_per_second)) : st
                                        tone: AppTheme.stateColor(st)
                                    }
                                }
                            }
                        }

                        // Right: clean action bar
                        RowLayout {
                            Layout.alignment: rowBody.columns === 2 ? Qt.AlignRight | Qt.AlignVCenter : Qt.AlignLeft
                            spacing: 6
                            AppButton {
                                visible: isFailed
                                text: "Diagnostics"
                                danger: true
                                onClicked: page.openFailure(modelData.id)
                            }
                            AppButton {
                                visible: isLive && !isImg
                                text: "Console"
                                flat: true
                                onClicked: page.openConsole(modelData.id)
                            }
                            AppButton {
                                visible: isImg
                                text: "Image Studio"
                                flat: true
                                onClicked: page.openImageStudio(modelData.id)
                            }
                            AppButton {
                                visible: isLive
                                text: "Unload"
                                danger: true
                                onClicked: if (page.store) page.store.unloadModel(modelData.id)
                            }
                            AppButton {
                                visible: !isLive
                                text: "Quick Load"
                                primary: true
                                onClicked: if (page.store) page.store.quickLoadModel(modelData.id)
                            }
                            AppButton {
                                text: "Configure…"
                                onClicked: page.configureModel(modelData.id)
                            }
                            AppButton {
                                visible: isChat
                                text: "Quantize"
                                flat: true
                                onClicked: page.quantizeModel(modelData.id)
                            }
                            AppButton {
                                text: "✎"; flat: true
                                onClicked: { renameDialog.targetModel = modelData; renameField.text = modelData.alias || ""; renameDialog.open() }
                            }
                            AppButton {
                                text: "✕"; flat: true
                                onClicked: page.requestDelete(modelData)
                            }
                        }
                    }
                }
            }
        }

        // ==================== MODE 2: HUGGING FACE HUB (Draggable SplitView!) ====================
        SplitView {
            id: hubSplit
            visible: page.mode === "hub"
            Layout.fillWidth: true
            Layout.fillHeight: true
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

            // Left pane: search + repository results
            Item {
                SplitView.preferredWidth: Math.max(320, Math.round(hubSplit.width * 0.44))
                SplitView.minimumWidth: 300
                SplitView.maximumWidth: Math.max(360, Math.round(hubSplit.width * 0.62))
                SplitView.fillHeight: true
                clip: true

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 10

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        SearchField {
                            id: hubSearchField
                            Layout.fillWidth: true
                            Layout.minimumWidth: 110
                            placeholderText: "Search GGUF / looped / diffusion or paste HF URL…"
                            onAccepted: page.searchHub()
                        }
                        AppComboBox {
                            Layout.preferredWidth: 138
                            readonly property var sorts: [
                                { "id": "downloads", "label": "Downloads" },
                                { "id": "trending",  "label": "Trending" },
                                { "id": "likes",     "label": "Likes" },
                                { "id": "lastModified", "label": "Recent" }
                            ]
                            model: sorts; textRole: "label"
                            onActivated: function(i) { page.hubSort = sorts[i].id; page.searchHub() }
                        }
                        AppButton {
                            text: page.hubSearching ? "…" : "Search"
                            primary: true
                            onClicked: page.searchHub()
                        }
                    }

                    Label {
                        visible: page.hubError !== ""
                        Layout.fillWidth: true
                        text: page.hubError
                        color: AppTheme.danger
                        font.pixelSize: AppTheme.fontSmall
                        wrapMode: Text.WordWrap
                    }

                    ListView {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        spacing: 8
                        model: page.hubResults
                        boundsBehavior: Flickable.StopAtBounds
                        ScrollBar.vertical: ScrollBar {}

                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool selected: !!(page.hubDetail && page.hubDetail.id === modelData.id)
                            width: ListView.view.width
                            implicitHeight: repoCol.implicitHeight + 22
                            radius: AppTheme.radius
                            color: selected ? AppTheme.surfaceSelected : (rHover.hovered ? AppTheme.surfaceHover : AppTheme.surface)
                            border.color: selected ? AppTheme.accent : AppTheme.border
                            HoverHandler { id: rHover }

                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: page.openHubRepo(modelData.id)
                            }

                            ColumnLayout {
                                id: repoCol
                                anchors.fill: parent
                                anchors.margins: 11
                                spacing: 6
                                RowLayout {
                                    Layout.fillWidth: true
                                    Label {
                                        text: modelData.id || ""
                                        color: AppTheme.text
                                        font.weight: Font.DemiBold
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Label {
                                        text: "↓ " + (modelData.downloads || 0)
                                        color: AppTheme.textFaint
                                        font.family: "monospace"
                                        font.pixelSize: AppTheme.fontSmall
                                    }
                                }
                                Flow {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Tag { visible: !!(modelData.looped); text: "Looped"; tone: AppTheme.loop }
                                    Tag { visible: !!(modelData.diffusion); text: modelData.diffusion || ""; tone: AppTheme.success }
                                    Tag { visible: !!(modelData.mtp); text: modelData.mtp || ""; tone: AppTheme.info }
                                    Tag { visible: !!(modelData.draft); text: modelData.draft || ""; tone: AppTheme.warning }
                                    Tag { visible: !!(modelData.embedding); text: modelData.embedding || ""; tone: AppTheme.info }
                                    Repeater {
                                        model: modelData.modalities || []
                                        delegate: Tag {
                                            required property string modelData
                                            visible: modelData !== "audio" || (page.store && page.store.experimentalAudio)
                                            text: modelData
                                            tone: AppTheme.accent
                                        }
                                    }
                                    Tag { visible: !!modelData.gated; text: "Gated"; tone: AppTheme.warning }
                                }
                            }
                        }
                    }
                }
            }

            // Right pane: Full-Height Inline Download Plan Builder
            Item {
                SplitView.fillWidth: true
                SplitView.minimumWidth: 360
                SplitView.fillHeight: true
                clip: true

                EmptyState {
                    visible: !page.hubDetail && !page.hubDetailLoading
                    anchors.centerIn: parent
                    width: Math.min(360, parent.width - 32)
                    icon: "⌕"
                    title: "Select a repository"
                    hint: "Pick a model on the left or paste any Hugging Face URL to build a custom download plan."
                }

                ColumnLayout {
                    visible: page.hubDetail !== null || page.hubDetailLoading
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 10

                    Label {
                        visible: page.hubDetailLoading
                        text: "Inspecting repository files and precisions…"
                        color: AppTheme.textDim
                    }

                    RowLayout {
                        visible: page.hubDetail !== null
                        Layout.fillWidth: true
                        spacing: 8
                        Label {
                            text: page.hubDetail ? page.hubDetail.id : ""
                            color: AppTheme.text
                            font.pixelSize: AppTheme.fontTitle
                            font.weight: Font.DemiBold
                            elide: Text.ElideMiddle
                            Layout.fillWidth: true
                        }
                        Tag { visible: page.hubDetailLooped !== ""; text: "Looped (" + page.hubDetailLooped + ")"; tone: AppTheme.loop }
                    }

                    Rectangle {
                        visible: page.hubDetail !== null && page.hubDetailLooped !== ""
                        Layout.fillWidth: true
                        implicitHeight: loopHint.implicitHeight + 16
                        radius: AppTheme.radiusSmall
                        color: Qt.alpha(AppTheme.loop, 0.12)
                        border.color: Qt.alpha(AppTheme.loop, 0.4)
                        Label {
                            id: loopHint
                            anchors.fill: parent
                            anchors.margins: 8
                            text: "Looped transformer repository detected. Requires llama.cpp build b12600+ (with PR #32694 & #32704 fixes) and loop-aware KV sizing."
                            color: AppTheme.loop
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: Text.WordWrap
                        }
                    }

                    // DownloadPlanPicker fills remaining height so its internal ListView
                    // scrolls cleanly while Precision presets and the Download bar stay pinned.
                    DownloadPlanPicker {
                        visible: page.hubDetail !== null
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        plan: page.hubPlan
                        experimentalAudio: !!(page.store && page.store.experimentalAudio)
                        onConfirmed: function(req) { page.downloadPlan(req) }
                    }
                }
            }
        }
    }
}
