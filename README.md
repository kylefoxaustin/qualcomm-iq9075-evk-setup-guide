# Qualcomm® Dragonwing™ IQ-9075 EVK — From Unboxing to an LLM on the NPU

A complete-beginner, hold-your-hand setup guide for the **Qualcomm Dragonwing IQ-9075 Evaluation Kit (EVK)** — the IQ-9075M System-on-Module (SoM) on the EVK mainboard, built around the **QCS9075 / Dragonwing IQ-9075** SoC.

This guide takes you from *"I just unboxed this thing and have no idea what any of these connectors are"* all the way to *"I am typing a prompt and watching an LLM stream tokens back to me, generated on the board's Hexagon NPU."*

> **Who this is for:** people who have **never** touched a Qualcomm/Snapdragon-class board, never heard of "EDL mode," "QDL," "Qualcomm Linux," "QAIRT," or "AI Hub," and want every single step spelled out. If you already know this ecosystem, you'll find this guide painfully slow — that's on purpose.

> **This guide is not affiliated with or endorsed by Qualcomm Technologies, Inc. or Canonical.** "Qualcomm," "Dragonwing," "Kryo," "Adreno," "Hexagon," and "Snapdragon" are trademarks of Qualcomm Incorporated, used here for identification only. Many tools and images referenced here are behind a free Qualcomm ID login and some are **export-controlled** — you download them yourself after accepting Qualcomm's terms.

---

## Table of Contents

1. [What this kit is and what we're building toward](#1-what-this-kit-is-and-what-were-building-toward)
2. [What you need before starting](#2-what-you-need-before-starting)
3. [Unboxing and physical setup](#3-unboxing-and-physical-setup)
4. [Option A — first boot with the preinstalled OS](#4-option-a--first-boot-with-the-preinstalled-os-prove-the-hardware-is-alive)
5. [Flashing Qualcomm Linux with QDL — PRIMARY PATH](#5-flashing-qualcomm-linux-with-qdl--primary-path)
6. [Verifying the device and the NPU are healthy](#6-verifying-the-device-and-the-npu-are-healthy)
7. [Setting up the host toolchain](#7-setting-up-the-host-toolchain)
8. [Hello-world LLM via Genie — the easy path](#8-hello-world-llm-via-genie--the-easy-path-option-a)
9. [Going bigger / gated weights](#9-going-bigger--gated-weights-option-b)
10. [Other models via AI Hub](#10-other-models-via-ai-hub-vision-onnx-runtime--tflite--qnn)
11. [Performance and benchmarks](#11-performance-and-benchmarks)
12. [Graduating to certified Ubuntu 24.04 — LATER, OPTIONAL](#12-graduating-to-certified-ubuntu-2404--later-optional)
13. [Where to go next](#13-where-to-go-next)
14. [Glossary](#14-glossary)
15. [Useful links](#15-useful-links)

---

## 1. What this kit is and what we're building toward

Before touching anything, build a **mental model**. Almost everything in this guide makes sense once you hold three pieces in your head and understand how they talk to each other.

### 1.1 The three-part mental model

**Piece 1 — The board (the IQ-9075 EVK).** This is the physical hardware on your desk. At its heart is the **Qualcomm Dragonwing IQ-9075 SoC** (also called **QCS9075**). A SoC ("System on Chip") is a single chip that packs together several different processors:

- an **8-core Kryo Gold Prime CPU** (the general-purpose brain, up to 2.36 GHz, roughly 227,000 DMIPS of integer compute),
- an **Adreno 663 GPU** (graphics + some compute),
- and — the star of this guide — **two Hexagon Tensor Processors (HTPs)**. The Hexagon is Qualcomm's **NPU** ("Neural Processing Unit"), a dedicated AI accelerator. This is the silicon that will actually run your neural network. It uses Hexagon architecture v73+ with both vector and matrix math extensions.

The SoC is mounted on a small board called a **SoM** ("System on Module") — here the **IQ-9075M** — and that SoM plugs into the larger **EVK mainboard** that carries all the connectors, power, storage, and radios. When this guide says "the board" or "the device," it means the whole EVK.

**Piece 2 — The host PC (your laptop/desktop).** You do **not** develop directly on the board. You use a normal **x86-64 Linux PC** to: flash the operating system onto the board, install Qualcomm's developer tools, and **compile/convert AI models** into a format the Hexagon NPU understands. The host PC and the board are two separate computers that talk over USB and the network.

**Piece 3 — Qualcomm AI Hub (a cloud service).** [AI Hub](https://aihub.qualcomm.com/get-started) is a free Qualcomm web service that takes a normal AI model (from PyTorch, ONNX, etc.) and **compiles it for Qualcomm hardware** — turning it into a "QNN context binary" or a ready-to-run "Genie bundle." AI Hub even has a fleet of **real Qualcomm devices in the cloud** you can run your model on to measure speed before you ever touch your own board. Critically, AI Hub's real cloud device for *this* board is listed as **"IQ9075-AA (100 TOPS) with Qualcomm Linux."** Remember that phrase — it's the reason for the next subsection.

**The end goal:** convert an LLM (large language model) into a Qualcomm-native bundle on the host, copy it to the board, and run it on the **Hexagon NPU**, streaming generated tokens back to your terminal.

### 1.2 Why this guide uses Qualcomm Linux as the PRIMARY operating system

The board can run more than one operating system. This guide makes **Qualcomm Linux** (Qualcomm's own Yocto-based reference Linux distribution) the **primary, default choice for every step**, for one concrete reason:

> **The entire AI/ML toolchain is validated against Qualcomm Linux.** AI Hub's real IQ-9075 cloud device runs *"IQ9075-AA (100 TOPS) with Qualcomm Linux."* The Genie/QAIRT recipes, the on-device library paths, and Qualcomm's published benchmark numbers all assume Qualcomm Linux. If you follow the validated path, the commands in this guide work as written and your performance numbers are comparable to Qualcomm's published ones.

**Certified Ubuntu 24.04 is also a real, fully legitimate option** — and a very pleasant one for day-to-day development. But in this guide it is treated as a deliberate **"graduate to this later"** path with its own dedicated **[Section 12](#12-graduating-to-certified-ubuntu-2404--later-optional)** — *not* as a co-equal first choice. The good news (explained in Section 12): the compiled model artifacts are operating-system-agnostic, so choosing Qualcomm Linux now does **not** lock you in or waste any work if you move to Ubuntu later.

So the spine of this guide is one continuous Qualcomm Linux flow:

```
flash Qualcomm Linux  →  verify the NPU is healthy  →  set up the host toolchain  →  run an LLM  →  benchmark
```

### 1.3 The two TOPS variants (don't be surprised)

You will see "100 TOPS" everywhere in marketing, but the SoC actually ships in **two variants**, and your EVK may be either:

- a **50 TOPS** variant (built with **2 PMICs** — power-management ICs), and
- a **100 TOPS** variant (built with **4 PMICs**).

"TOPS" = trillions of operations per second (here, dense INT8). Qualcomm's headline LLM figure for this SoC is **Llama 2 13B at about 12 tokens/second**. Both variants are real products; don't assume you have the 100 TOPS part just because the box art says so — Section 6 shows how to check what you actually have.

---

## 2. What you need before starting

Gather all of this **before** you start, so you're not stuck halfway through hunting for a cable or waiting on an account approval.

### 2.1 The kit itself

The IQ-9075 EVK ships with the items listed in [Section 3](#3-unboxing-and-physical-setup). Open the box but don't plug anything in yet.

### 2.2 A host PC

- A computer running **Ubuntu Linux 22.04 LTS or 24.04 LTS, x86-64 (Intel/AMD 64-bit)**. This is *strongly* preferred — Qualcomm's flashing tools, the QAIRT SDK, and the Python AI tooling are all most heavily tested on Ubuntu x86-64.
- macOS and Windows *can* be made to work for some steps, but every command in this guide assumes Ubuntu x86-64. If you only have Windows, the simplest path is to install Ubuntu (dual-boot or a dedicated machine); WSL2 can have USB pass-through headaches during flashing.
- At least ~30 GB of free disk (SDKs + model bundles add up) and a reliable internet connection.

### 2.3 Accounts you must create (all free)

You need several free accounts. Create them now; some require email verification.

1. **A Qualcomm ID.** This single login unlocks the Qualcomm developer site, the documentation downloads, the Qualcomm Package Manager (QPM3), the QAIRT SDK, the QDL flashing tool, and the Qualcomm Linux images. Create one at the Qualcomm account sign-up page (linked in [Section 15](#15-useful-links)).
2. **A Qualcomm AI Hub account + API token.** AI Hub uses the same Qualcomm ID. After signing in to [AI Hub](https://aihub.qualcomm.com/get-started), you'll generate a personal **API token** (Account → Settings → API Token) that authenticates the `qai-hub` tool on your host. You'll paste it in [Section 7](#7-setting-up-the-host-toolchain).
3. **A Hugging Face account.** Needed later for **gated model weights** — for example, Meta's Llama models require you to accept a license on Hugging Face before you can download the weights. Create the account and, when you reach [Section 9](#9-going-bigger--gated-weights-option-b), request access to the specific model you want.

> **A note on export control:** several downloads (the QAIRT SDK, QDL, OS images) are **export-controlled**. When you download them you may have to accept additional terms and confirm eligibility. This is normal and is handled on Qualcomm's site — this guide never gives you a "deep" direct download link that bypasses it.

**How you know it worked:** you can log in to the Qualcomm developer site, you can see your AI Hub API token on screen, and you have a Hugging Face account you can log into. ✅

---

## 3. Unboxing and physical setup

In this section you'll identify every part and connector. **Do not power on yet** — we cable everything first, then boot in Section 4.

### 3.1 What's in the box

Lay everything out. Per Qualcomm's official Quickstart (doc 80-80022-263), the IQ-9075 EVK kit includes:

- the **EVK board** (IQ-9075M SoM already mounted on the mainboard),
- a **power supply** with a **Type-C-to-barrel-plug adapter** (this is how the 20 V reaches the board's barrel jack),
- a **65 W fan/heatsink cooler** assembly with mounting hardware,
- the **NFA765A Wi-Fi/Bluetooth module** plus **RF antenna cables/antennas**,
- a **USB Type-C cable** (with a Type-A adapter) and a **micro-USB cable** (with a Type-A adapter),
- a **mini-DisplayPort-to-DisplayPort (miniDP→DP) cable**,
- **two mini speakers**,
- a **PCIe edge-card adapter for NVMe**,
- a **pick tool** — a small plastic tool for flipping the tiny **DIP switches** (you'll need this in Section 5),
- a **pin row header** for the low-speed connector.

> **If something's missing:** check the official Quickstart "Get familiar with the board" page and the EVK product brief (both linked in [Section 15](#15-useful-links)) for the exact bill of materials for your kit revision, since contents vary slightly by region/SKU.

### 3.2 Attach the cooler — do this first, it is not optional

The QCS9075 is an industrial, high-performance SoC and **will overheat and throttle (or shut down) without active cooling**. The kit includes a **65 W fan/cooler** for exactly this reason.

**Step 3.2.1 —** Following the mounting hardware in the kit, seat the fan/heatsink onto the SoM/SoC and secure it with the provided screws/clips.

**Step 3.2.2 —** Connect the fan's power lead to its header on the board.

**How you know it worked:** the cooler is mechanically solid (it doesn't wobble) and the fan connector is seated. ✅ You will confirm the fan actually *spins* when you power on in Section 4.

> **If this didn't work / you're unsure:** do not power the board for more than a few seconds without cooling attached. If the fan never spins at power-on, power off immediately and recheck the fan connector.

### 3.3 Install the Wi-Fi module and antennas

**Step 3.3.1 —** If the **NFA765A** module isn't already installed, seat it in its M.2 slot and secure it.

**Step 3.3.2 —** Attach the **RF cables** from the module to the antenna connectors / antennas.

**How you know it worked:** the module is seated flat and screwed down, and each tiny RF connector clicks onto its u.FL pad. ✅

> You can skip Wi-Fi entirely and use **wired Ethernet** for everything in this guide — that's simpler and more reliable for first bring-up. If so, you can leave Wi-Fi for later.

### 3.4 Locate the important connectors and switches

Sit the board in front of you and **find each of these** before cabling. Exact placement varies by board revision, so use the silkscreen labels and the official "hardware overview" / "set up the device" pages (linked in [Section 15](#15-useful-links)) for your revision.

| What | Why you care | Notes |
|------|--------------|-------|
| **Power barrel jack (20 V from the 160 W PSU)** | Main power. | ⚠️ The board is powered by the barrel jack, **not** USB-C. |
| **Debug UART (micro-USB)** | Your **serial console** — the text window into the board's boot and login, even with no network or display. | Routed through an onboard USB-to-serial bridge; **115200 baud**. |
| **USB-C "upgrade"/dual-role port** | The port the host uses to **flash** the board (and to talk ADB). | This is the port that enumerates in **EDL/QDL mode**. |
| **Boot-mode DIP switches / boot button** | Used to force the board into **EDL mode** (download mode) for flashing. | ⚠️ **The exact switch number differs across board revisions and sources** (you'll see S5-4, S2-8, or "DIP 3" mentioned). **Do not trust a hard-coded number** — follow the official "Set up the device" page for *your* revision, and confirm via the `lsusb` check in Section 5. Use the **pick tool** included in the kit to flip these tiny switches. |
| **2× mini-DisplayPort** (one supports MST) | Local display output. | Use the included **miniDP→DP** adapter. There is **no HDMI**. |
| **2.5 GbE RJ45 (Ethernet)** | Wired networking — recommended for bring-up. | QCA8081 PHY. |

### 3.5 Cable it up (still powered off)

**Step 3.5.1 —** Plug the **micro-USB** cable into the board's **debug UART** port and into your host PC. This is your serial console.

**Step 3.5.2 —** Plug the **USB-C** cable into the board's **USB-C upgrade/dual-role** port and into your host PC. This is the flashing link.

**Step 3.5.3 —** Plug an **Ethernet** cable from the board's RJ45 into your network/router.

**Step 3.5.4 —** *(Optional, for local display)* Connect a monitor to a **mini-DP** port using the miniDP→DP adapter.

**Step 3.5.5 —** Connect the **160 W PSU** to the barrel jack but **leave it switched off / unplugged at the wall** for now.

> **The two-cable rule — memorize it:** bring-up uses **both** USB cables at once. **micro-USB = serial console (you read text from it). USB-C = flashing/ADB (the host pushes software over it).** Mixing these two up is the single most common beginner confusion.

**How you know it worked:** four cables are connected (micro-USB, USB-C, Ethernet, power) and the PSU is still off. ✅

---

## 4. Option A — first boot with the preinstalled OS (prove the hardware is alive)

**Goal:** before you flash *anything*, confirm the board powers on, the fan spins, and you get text on the serial console. This separates "dead board / bad cable" problems from "flashing" problems later.

### 4.1 Open a serial console on the host

The serial console is a plain-text terminal connected over the micro-USB cable. You need a terminal program. We'll use `minicom`.

**Step 4.1.1 —** Install serial tools on the host. This installs `minicom` (a serial terminal) and `lsusb` (lists USB devices):

```bash
sudo apt update
sudo apt install -y minicom usbutils
```

**Step 4.1.2 —** With the board still **off**, list serial devices so you can tell which one appears when the board powers on:

```bash
ls /dev/ttyUSB* 2>/dev/null; ls /dev/ttyACM* 2>/dev/null
```

Note what's there (often nothing yet). The board's UART bridge typically shows up as `/dev/ttyUSB0` (sometimes several `ttyUSB*` appear — the console is usually the **first** one).

**Step 4.1.3 —** Add yourself to the `dialout` group so you can use the serial port without `sudo`. This change takes effect after you log out and back in:

```bash
sudo usermod -aG dialout "$USER"
```

> **If this didn't work:** if you don't want to log out right now, you can just run `minicom` with `sudo` for the moment.

### 4.2 Power on and watch

**Step 4.2.1 —** Open the serial console at **115200 baud, 8 data bits, no parity, 1 stop bit (8N1), no flow control**:

```bash
sudo minicom -D /dev/ttyUSB0 -b 115200
```

Inside minicom, if you need to change settings: press `Ctrl-A` then `O`, go to "Serial port setup," and make sure it reads `115200 8N1` with hardware and software flow control **OFF**.

**Step 4.2.2 —** Now switch the **160 W PSU on** (and turn on the board's power switch if it has one).

**How you know it worked:**
- The **fan spins up**. ✅
- You see **boot text scrolling** in the minicom window — bootloader messages, then kernel/Linux boot messages from the preinstalled OS. ✅

> **If this didn't work — garbled text:** the characters look like random symbols → your baud rate is wrong. Confirm 115200 8N1. If still garbled, you may be on the wrong `/dev/ttyUSB*` channel — quit minicom (`Ctrl-A` then `X`) and try `/dev/ttyUSB1`, `ttyUSB2`, etc.
>
> **If this didn't work — nothing at all:** confirm the micro-USB cable is in the **debug UART** port (not a USB-C port), that the board has power (fan spinning), and that you opened the right device node. Run `lsusb` and `ls /dev/ttyUSB*` in another terminal to see whether the UART bridge enumerated.

### 4.3 What "alive" means here

At minimum, you don't *need* to do anything with the preinstalled OS — its job right now is to prove the silicon, power, cooling, and your serial console all work. Once you've seen it boot, you're ready to flash the OS *you* want.

> If your board boots only to a bootloader prompt rather than a full Linux login, that's still proof the board and console work — just proceed to flashing in Section 5.

### 4.4 (Optional but fun) See AI running before you flash anything — Qdemo

The EVK **ships preinstalled with Qualcomm Linux and a GUI app called "Qdemo"** that runs AI and multimedia samples "with just a few clicks," no host setup required. Running it now is a great way to watch the NPU do real work before you commit to flashing. This maps to Step 2 ("Run sample applications") of Qualcomm's official Quickstart.

**Step 4.4.1 —** Connect a monitor to **DisplayPort0** using the included **miniDP→DP** cable, plus a USB mouse and keyboard. (There is **no HDMI** port — an HDMI monitor needs an adapter that isn't included.)

**Step 4.4.2 —** Power on and let the preinstalled Qualcomm Linux desktop come up, then launch **Qdemo**. The sample apps include:

- **AI:** *ObjectDetection*, *FaceDetection* (uses a Qualcomm AI Hub detection model), *Multistream* (object detection across input streams), *Daisychain Pose* (cascaded detection + classification), *Parallel-AI-Fusion* (detect + classify + pose + segmentation).
- **Multimedia:** *DashCamera* (two camera sensors at once), *Record live video*, *VideoWall* (concurrent MP4/AVC playback).

**How you know it worked:** a sample runs on the monitor — e.g. boxes drawn around detected objects — proving the **Hexagon NPU** is doing inference. ✅

> **If this didn't work — the Qdemo launcher icon does nothing:** on some Qualcomm Linux releases (e.g. QLI 2.0 RC3) the **GUI launcher icon for Qdemo isn't supported**. The fix is to run it from the device terminal with `sudo` (using the documented "Config#2" option). Follow the official "Run sample applications" page (linked in [Section 15](#15-useful-links)) for the exact command for your release.

> **Note:** running Qdemo is entirely optional. Whether or not you try it, the next section flashes a clean, known-good Qualcomm Linux image so everyone starts the AI toolchain from the same place.

---

## 5. Flashing Qualcomm Linux with QDL — PRIMARY PATH

This is the core of the guide. You'll install **Qualcomm Linux** (the Yocto-based reference distro; its build/image machine name is **`qcs9075-iq-9075-evk`**) onto the board's UFS storage using Qualcomm's **QDL** flashing tool while the board is in **EDL mode**.

### 5.1 The concepts you need first (read before doing)

**What is EDL mode?** **EDL = Emergency Download mode.** It's a special low-level state, baked into Qualcomm SoCs, where the chip stops trying to boot its own OS and instead waits to *receive* software over USB from a host. You put the board into EDL mode to flash it. In EDL mode the board appears to your host as a specific USB device (you'll confirm this below).

**What is QDL?** **QDL = Qualcomm Device Loader**, the host-side command-line tool that talks to a board in EDL mode and writes images to its storage. It works by first sending a small program called a **"firehose" programmer** (a `prog_firehose_ddr.elf` file) to the board's RAM; that programmer then does the actual writing of partitions, guided by XML files (`rawprogram*.xml`, `patch*.xml`) that describe the partition layout.

**What gets flashed, and in what order?** For the IQ-9075 the image set is written in a specific sequence:

1. **CDT** — the "Configuration Data Table" that tells the board about its own hardware (RAM, etc.).
2. **UFS provisioning** — initializes/partitions the onboard UFS storage.
3. **SAIL** — the **Safety Island** image (specific to the IQ-9075 / IQ-8275 family).
4. **Main OS image** — Qualcomm Linux itself (`qcs9075-iq-9075-evk`).

You generally don't memorize this; the flashing scripts/XML for the image package handle the order. But knowing the four stages helps you understand the progress messages.

### 5.2 Get QDL and the Qualcomm Linux image

Both downloads require your Qualcomm ID, and some require accepting export-control terms. **Do not** look for a magic direct link — go through Qualcomm's site.

**Step 5.2.1 — Get QDL.** Download **QDL** (e.g. a build named like `QDL_2.3.9_Linux_x64`) from the **Qualcomm Software Center** / **Qualcomm Package Manager (QPM3)** (links in [Section 15](#15-useful-links)). Unpack it and note the path to the `qdl` binary.

**Step 5.2.2 — Get the Qualcomm Linux image.** From the Qualcomm Linux / IQ-9075 software pages (Section 15), download the Qualcomm Linux image package for the **`qcs9075-iq-9075-evk`** machine. Unpack it; inside you'll find the `prog_firehose_ddr.elf` programmer and the `rawprogram*.xml` / `patch*.xml` files plus the partition images.

**How you know it worked:** you have a `qdl` executable, and a folder of image files that includes a `prog_firehose_ddr.elf` and several `rawprogram*.xml` files. ✅

### 5.3 Prepare the host to talk to a board in EDL mode

When a Qualcomm board is in EDL mode, Linux sees it as USB vendor:product **`05c6:9008`**. Two host-side things commonly block flashing: permissions, and Ubuntu's ModemManager grabbing the port.

**Step 5.3.1 — Add a udev rule** so your user is allowed to talk to the EDL device. This writes a rule granting open permissions to the `05c6:9008` device:

```bash
sudo tee /etc/udev/rules.d/51-qcom-edl.rules >/dev/null <<'EOF'
SUBSYSTEMS=="usb", ATTRS{idVendor}=="05c6", ATTRS{idProduct}=="9008", MODE="0666"
EOF
```

**Step 5.3.2 — Reload the udev rules** so the new rule takes effect without a reboot:

```bash
sudo udevadm control --reload-rules && sudo udevadm trigger
```

**Step 5.3.3 — Stop ModemManager**, a background service that will otherwise try to "claim" the Qualcomm USB endpoint the instant it appears and ruin your flash:

```bash
sudo systemctl stop ModemManager
```

> If you flash often and don't use cellular modems on this PC, you can disable it permanently: `sudo systemctl disable --now ModemManager`.

### 5.4 Put the board into EDL mode

**Step 5.4.1 —** With the board cabled as in Section 3 (both USB cables connected) and powered, trigger EDL using the method for **your board revision**. There are two common ways:

- **The boot-mode switch/button:** using the kit's **pick tool**, set the designated boot DIP switch to the EDL position (⚠️ the exact switch number — S5-4, S2-8, "DIP 3," etc. — **varies by revision**; follow the official "Set up the device" page for your board), then power-cycle.
- **From software, if an OS is running:** reboot the board into EDL with a command (e.g. `reboot edl` from the board's own shell, or `adb reboot edl` from the host if ADB is available).

> **Do not trust any single hard-coded switch number from the internet (including this guide).** Board revisions differ. The **authoritative confirmation** that you're in EDL mode is the `lsusb` check in the next step — trust that, not the switch label.

**Step 5.4.2 — Confirm the host sees the board in EDL/QDL mode.** Run:

```bash
lsusb
```

**How you know it worked:** the output contains a line like:

```
Bus 001 Device 010: ID 05c6:9008 Qualcomm, Inc. Gobi Wireless Modem (QDL mode)
```

The **`05c6:9008`** and **`(QDL mode)`** are the proof. ✅ This single line is the most important success signal in the whole flashing process.

> **If this didn't work — no `05c6:9008` line:**
> 1. Make sure **ModemManager is stopped** (`sudo systemctl stop ModemManager`) and retry `lsusb`.
> 2. **Power-cycle properly:** switch the PSU off, unplug it from the wall, wait a few seconds, plug back in, redo the EDL trigger.
> 3. Confirm the **USB-C** cable (not the micro-USB) is in the board's **upgrade/dual-role** port and into the host.
> 4. Double-check you used the correct boot switch/button for your board revision.

### 5.5 Flash the image

**Step 5.5.1 —** Change into the unpacked Qualcomm Linux image directory (the one containing `prog_firehose_ddr.elf` and the `rawprogram*.xml` files):

```bash
cd /path/to/qcs9075-iq-9075-evk/images
```

**Step 5.5.2 —** Run QDL. This tells QDL to use UFS storage, load the firehose programmer, and apply all the `rawprogram*` and `patch*` XML descriptions (which together write CDT, UFS provisioning, SAIL, and the OS):

```bash
qdl --storage ufs prog_firehose_ddr.elf rawprogram*.xml patch*.xml
```

(If your image package ships a vendor flashing script that wraps QDL for you and enforces the CDT → UFS → SAIL → OS order, prefer that script — it exists precisely so you don't have to assemble the arguments by hand.)

**How you know it worked:** QDL prints progress as it sends the programmer and writes each partition, and finishes **without errors** (no timeouts, no "failed to open device"). On the **serial console** you'll see the board reset and begin booting the freshly flashed OS. ✅

> **If this didn't work:**
> - *"failed to open device" / device not found* → you're not actually in EDL mode (re-run the `lsusb` check in 5.4.2) or the udev rule/ModemManager step was skipped (5.3).
> - *Flash starts then stalls/times out* → try a different USB port directly on the host (avoid hubs), and a known-good USB-C cable.
> - *If you flashed a switch-based EDL* → remember to set the boot switch **back** to the normal-boot position afterward, or the board will keep re-entering EDL instead of booting.

### 5.6 First boot, login, and network

**Step 5.6.1 —** After flashing, ensure any EDL boot switch is back in **normal boot** position, then power-cycle the board while watching the serial console (minicom at 115200).

**Step 5.6.2 —** Log in at the serial console prompt. Qualcomm Linux's default login is the user **`root`**. (If a password is requested and the default isn't accepted, consult the IQ-9075 EVK user guide for your image's documented default — see [Section 15](#15-useful-links).)

**How you know it worked:** you reach a shell prompt on the board (e.g. `root@qcs9075-iq-9075-evk:~#`). ✅

**Step 5.6.3 — Get on the network.** With the Ethernet cable connected, check that the board pulled an IP address via DHCP. This prints the board's network interfaces and addresses:

```bash
ip addr
```

Look for an `inet` address on the Ethernet interface (e.g. `eth0`). Then confirm internet access:

```bash
ping -c 3 8.8.8.8
```

**How you know it worked:** the Ethernet interface has an IP address and the ping gets replies. ✅

> **If this didn't work:** confirm the cable is in the RJ45 and your router does DHCP. If you must use Wi-Fi instead, connect with NetworkManager: `nmcli dev wifi connect "<YOUR_SSID>" password "<YOUR_PASSWORD>"`, then re-check `ip addr`. A wrong system clock can later break secure downloads — set time with `date` or enable NTP if needed.

You now have a known-good Qualcomm Linux system on the board, on the network. The rest of the guide builds on this.

---

## 6. Verifying the device and the NPU are healthy

Before investing time in the AI toolchain, confirm the board is what you think it is and that the **Hexagon NPU + its runtime** are present and reachable. Run these **on the board** (over the serial console, or over SSH once you set that up — see the tip at the end of this section).

### 6.1 Confirm the OS and the SoC

**Step 6.1.1 —** Print the OS release info. This confirms you're on Qualcomm Linux:

```bash
cat /etc/os-release
```

**Step 6.1.2 —** Print the kernel version:

```bash
uname -a
```

**Step 6.1.3 —** Look at what the kernel detected for the SoC/machine. This often reveals the QCS9075 / IQ-9075 machine name:

```bash
cat /sys/devices/soc0/machine 2>/dev/null
cat /proc/cpuinfo | grep -i -m1 "model name\|Hardware\|Processor"
```

**How you know it worked:** `os-release` clearly identifies Qualcomm Linux, and the SoC/machine strings reference the QCS9075 / `qcs9075-iq-9075-evk` platform. ✅

### 6.2 Confirm the NPU / Hexagon / DSP plumbing is present

The Hexagon NPU is driven through Qualcomm's **fastRPC** mechanism (it bridges the CPU and the Hexagon DSP) and is used by the **QAIRT** runtime. You can confirm the kernel-side plumbing exists.

**Step 6.2.1 —** Check for the fastRPC / DSP device nodes that the NPU runtime uses. This lists any present:

```bash
ls -l /dev/fastrpc* 2>/dev/null
ls -l /dev/*rpc* 2>/dev/null
```

**Step 6.2.2 —** Check that the remoteproc / DSP subsystems show up (these manage the co-processors, including the compute DSP that hosts Hexagon NN workloads):

```bash
ls /sys/class/remoteproc/ 2>/dev/null
for f in /sys/class/remoteproc/remoteproc*/name; do echo -n "$f: "; cat "$f"; done 2>/dev/null
```

**How you know it worked:** you see one or more `fastrpc`/`rpc` device nodes, and remoteproc entries naming DSP/compute subsystems. ✅ These are the channels the NPU runtime uses to offload work to Hexagon.

> **If this didn't work:** if `/dev/fastrpc*` is entirely absent, the AI runtime won't be able to reach the NPU. Re-confirm you flashed the **Qualcomm Linux** image for `qcs9075-iq-9075-evk` (not a generic Linux), since the NPU drivers/firmware ship with it. A reflash (Section 5) is the usual fix.

### 6.3 Note your TOPS variant

There isn't a single universal command that prints "50" or "100 TOPS," because that's a product/hardware variant (2 vs 4 PMICs). Record which variant your kit is (from its part number / documentation), because it affects expected performance and which AI Hub cloud device matches yours. When in doubt, treat performance comparisons as approximate.

> **Tip — switch from the serial cable to SSH now.** Working over a serial console is slow and clunky. Since the board is on the network (Section 5.6), connect from your host instead: `ssh root@<board-ip>` (use the IP from `ip addr`). For your own safety, change the default password on the board with `passwd` once you're in — it's now reachable on your network. From here on you can run the board-side commands over SSH.

---

## 7. Setting up the host toolchain

Now prepare your **x86-64 Ubuntu host** to compile models (via AI Hub) and to produce on-device LLM runtimes (via the QAIRT SDK's **Genie**). Two pieces:

- **`qai-hub` + `qai-hub-models`** — Python packages that talk to Qualcomm AI Hub to compile/convert models and download ready-made bundles.
- **QAIRT SDK** — Qualcomm's AI runtime SDK that provides **Genie** (the on-device LLM runner, `genie-t2t-run`) and the model-export tooling. Obtained via the **Qualcomm Package Manager (QPM3)**.

Both the Python tooling and QAIRT standardize on **Python 3.10**.

### 7.1 Install Miniconda (to get a clean Python 3.10 environment)

We use conda so the exact Python version is isolated from your system Python.

**Step 7.1.1 —** Download and install Miniconda (skip if you already have conda). This fetches the installer and runs it:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p "$HOME/miniconda3"
```

**Step 7.1.2 —** Initialize conda for your shell, then restart the shell (close and reopen the terminal, or `source ~/.bashrc`):

```bash
"$HOME/miniconda3/bin/conda" init bash
```

**How you know it worked:** a new terminal shows `(base)` at the start of your prompt, and `conda --version` prints a version. ✅

### 7.2 Create the AI Hub Python environment

**Step 7.2.1 —** Create a Python **3.10** environment named `qai_hub`. The `python=3.10` is important — the tooling expects it:

```bash
conda create -y python=3.10 -n qai_hub
```

**Step 7.2.2 —** Activate it. You must do this in any terminal where you run the AI tools:

```bash
conda activate qai_hub
```

**Step 7.2.3 —** Install the two Qualcomm Python packages. `qai-hub` is the client for the cloud service; `qai-hub-models` is the library of ready-to-export models and recipes:

```bash
pip install qai-hub qai-hub-models
```

**How you know it worked:** `pip show qai-hub` prints package info, with no install errors. ✅

### 7.3 Connect the client to your AI Hub account

**Step 7.3.1 —** Get your API token: sign in to [AI Hub](https://aihub.qualcomm.com/get-started), go to **Account → Settings → API Token**, and copy it.

**Step 7.3.2 —** Configure the client with your token (paste your real token in place of `<TOKEN>`). This writes your credentials locally so `qai-hub` can authenticate:

```bash
qai-hub configure --api_token <TOKEN>
```

**Step 7.3.3 —** Verify the host can reach AI Hub and list real Qualcomm devices. This Python one-liner asks AI Hub for the device list:

```bash
python -c "import qai_hub as hub; print(hub.get_devices())"
```

**How you know it worked:** you get back a list of devices. Among them you should find the IQ-9075 entry — recall AI Hub's real cloud device for this board is **"IQ9075-AA (100 TOPS) with Qualcomm Linux."** ✅ Seeing it confirms your token works *and* reaffirms why Qualcomm Linux is the validated target.

> **If this didn't work:** a token/auth error means the token was mistyped or expired — regenerate it on AI Hub and re-run `qai-hub configure`. A network error usually means a proxy/firewall is blocking outbound HTTPS.

### 7.4 Install the QAIRT SDK (for Genie / on-device runtime)

**QAIRT** (Qualcomm AI Runtime; also known as **Qualcomm AI Engine Direct / QNN**, and it integrates the older **SNPE**) provides the on-device runtime and the **Genie** LLM runner. You install it via **QPM3**.

**Step 7.4.1 —** Install the **Qualcomm Package Manager (QPM3)** on your host from the Qualcomm site (link in [Section 15](#15-useful-links)). It's a login-gated download; install it per its instructions.

**Step 7.4.2 —** Using QPM3, find and install the **QAIRT SDK** (follow the official "Install QAIRT SDK" instructions — link in Section 15). This may require accepting export-control terms.

**How you know it worked:** QPM3 reports the QAIRT SDK installed, and you can locate the SDK directory it created (it contains the runtime libraries and the `genie-t2t-run` binary plus per-architecture library folders you'll use in Sections 8–9). ✅

> **Optional, container-based alternative:** QAIRT is also published as **Docker images**, including a **9075-specific** one. If you prefer a reproducible container over a local QPM3 install, you can pull that image instead and run the runtime inside it. (See the QAIRT install docs in Section 15.)

> **If this didn't work:** QPM3 issues are almost always login/entitlement related — make sure you're signed in with the Qualcomm ID that has accepted the relevant terms.

---

## 8. Hello-world LLM via Genie — the easy path (Option A)

**Goal:** the satisfying milestone — type a prompt and get tokens back, generated on the board's NPU. The easiest route uses a **ready-made Genie bundle** that AI Hub Models publishes, so you don't compile anything yourself yet.

**What is Genie?** Genie is the **on-device LLM runtime** that ships with QAIRT. Its command-line tool is **`genie-t2t-run`** ("text-to-text run"). You give it a config file (which points at the compiled model files) and a prompt, and it streams generated text.

Qualcomm's reference recipe for this lives in the **`qualcomm/ai-hub-apps`** GitHub repo under **`tutorials/llm_on_genie`** (running example: **Qwen3-4B**; that tutorial documents both Option A and Option B). See [Section 15](#15-useful-links).

### 8.1 Get a ready-made Genie bundle

**Step 8.1.1 —** In your activated `qai_hub` environment (`conda activate qai_hub`), follow the `llm_on_genie` tutorial's **Option A** to download a prebuilt Genie bundle for a small instruct model (for example **Qwen3-4B**, or another model the tutorial offers as a ready-made AI Hub asset). The tutorial gives the exact fetch command for the current asset.

The result is a **bundle directory** containing the compiled model context binaries, a tokenizer, and a `genie_config.json` (the config that tells Genie how to run this specific model).

**How you know it worked:** you have a bundle folder on the host containing a `genie_config.json` and the model's compiled `.bin`/context files. ✅

### 8.2 Copy the bundle and the Genie runtime to the board

**Step 8.2.1 —** Copy the Genie bundle to the board over the network with `scp` (replace `<board-ip>`). This sends the whole bundle folder to the board:

```bash
scp -r ./genie_bundle root@<board-ip>:/opt/genie_bundle
```

**Step 8.2.2 —** Make sure the **Genie runtime binary (`genie-t2t-run`) and the matching QAIRT device libraries** are also on the board. These come from the QAIRT SDK you installed (Section 7.4); copy the appropriate device/architecture libraries and the `genie-t2t-run` binary into the bundle directory (or a directory on the board) following the `llm_on_genie` tutorial's layout. (On Qualcomm Linux the validated library paths match the tutorial — this is one of the concrete payoffs of using the primary OS.)

**How you know it worked:** on the board, `ls /opt/genie_bundle` shows `genie-t2t-run`, the `.so` runtime libraries, the model context binaries, and `genie_config.json`. ✅

### 8.3 Run the model on the NPU

**Step 8.3.1 —** SSH into the board and change into the bundle directory:

```bash
ssh root@<board-ip>
cd /opt/genie_bundle
```

**Step 8.3.2 —** Tell the dynamic linker to load the runtime libraries from the current directory. This sets the library search path to the bundle folder so `genie-t2t-run` finds its `.so` files:

```bash
export LD_LIBRARY_PATH=$PWD
```

**Step 8.3.3 —** Run Genie with the bundle's config and your prompt. `-c` points at the config file; `-p` is the prompt:

```bash
./genie-t2t-run -c genie_config.json -p "Write a haiku about edge AI."
```

**How you know it worked:** the model loads and **streams generated text back into your terminal**, token by token — produced on the board's Hexagon NPU. 🎉 ✅ That's the milestone in this guide's title.

> **If this didn't work:**
> - *`error while loading shared libraries: ...`* → you forgot `export LD_LIBRARY_PATH=$PWD`, or the QAIRT `.so` files aren't in the directory (revisit 8.2.2).
> - *Config/model file not found* → run the command from **inside** the bundle directory, and confirm `genie_config.json`'s paths match the files present.
> - *Out-of-memory / killed* → pick a smaller model. As a rule of thumb, plan ~**12 GB+** of memory for ~3B models and **16 GB+** for 7B-class or 4096-context models. The EVK's **36 GB** clears both comfortably, but other processes can still crowd it.

---

## 9. Going bigger / gated weights (Option B)

**Goal:** instead of a prebuilt bundle, **export a model yourself** with `qai-hub-models`, targeting the IQ-9075's chipset string **`qualcomm-qcs9075`**. This is the path you must use for **gated weights** like Meta's **Llama** models, where you have to accept a license and supply your own access to the weights.

### 9.1 Get access to the gated weights (Llama example)

**Step 9.1.1 —** On [Hugging Face](https://huggingface.co), open the model you want (e.g. a Llama 3.2 3B instruct model), and **request/accept access** on its model page. Approval can be near-instant or take a while depending on the model.

**Step 9.1.2 —** Log your host into Hugging Face so the exporter can fetch the weights. This stores your HF token locally:

```bash
pip install -U huggingface_hub
huggingface-cli login
```

**How you know it worked:** the Hugging Face model page shows you have access, and `huggingface-cli whoami` prints your username. ✅

### 9.2 Export the model into a Genie bundle

**Step 9.2.1 —** In the `qai_hub` environment, run the model's **export** module, targeting the IQ-9075 chipset. The pattern is `python -m qai_hub_models.models.<model>.export --chipset qualcomm-qcs9075 ...`. For example, to export a Qwen 2.5 1.5B instruct model into a Genie bundle:

```bash
python -m qai_hub_models.models.qwen2_5_1_5b_instruct.export \
  --chipset qualcomm-qcs9075 \
  --skip-profiling \
  --output-dir genie_bundle
```

For a gated Llama model you'd use that model's export module instead (see the model's page in `qai-hub-models`), having completed the Hugging Face access step above. The key constant is **`--chipset qualcomm-qcs9075`** — that's the IQ-9075's chipset identifier.

**What the flags mean:** `--chipset qualcomm-qcs9075` targets this board's SoC; `--skip-profiling` skips the optional cloud speed-measurement step (faster export); `--output-dir genie_bundle` writes the finished bundle to a folder called `genie_bundle`.

**How you know it worked:** the export completes and `genie_bundle/` contains compiled context binaries, a tokenizer, and a `genie_config.json` — the same shape of bundle you got in Section 8. ✅

> **If this didn't work:**
> - *Gated-weights / 401 / access error* → your Hugging Face access to that model isn't approved yet, or you didn't `huggingface-cli login` (revisit 9.1).
> - *Wrong chipset / unsupported* → confirm the chipset string is exactly `qualcomm-qcs9075`.
> - *Export is slow* → exporting/compiling larger models legitimately takes a while and uses AI Hub's cloud compile; let it run.

### 9.3 Deploy and run it

This is identical to **[Section 8.2–8.3](#82-copy-the-bundle-and-the-genie-runtime-to-the-board)**: `scp` the new `genie_bundle` to the board, ensure `genie-t2t-run` + QAIRT libs are present, `export LD_LIBRARY_PATH=$PWD`, then `./genie-t2t-run -c genie_config.json -p "<your prompt>"`.

**How you know it worked:** your self-exported, possibly-larger model streams tokens on the board. ✅ Mind the memory guidance from Section 8.3 when choosing model size.

---

## 10. Other models via AI Hub (vision: ONNX Runtime / TFLite / QNN)

LLMs via Genie are one path. AI Hub also compiles **vision and other models** — image classification, object detection, segmentation, etc. — but these run through a **different on-device runtime** than Genie.

### 10.1 The key distinction

- **Genie** (Sections 8–9) is specifically the **LLM** text-generation runtime.
- **Vision/other models** are typically run via **ONNX Runtime**, **TensorFlow Lite (TFLite)**, or directly as a **QNN context binary** through the QAIRT runtime. AI Hub compiles your source model into one of these target formats for the `qualcomm-qcs9075` chipset.

### 10.2 The general flow

**Step 10.2.1 —** Browse the model zoo in **`qai-hub-models`** (the [GitHub repo](https://github.com/qualcomm/ai-hub-models) / [PyPI page](https://pypi.org/project/qai-hub-models/)) and pick a vision model. Each model has its own page with the exact export command.

**Step 10.2.2 —** Export/compile it for the board with AI Hub, targeting `--chipset qualcomm-qcs9075` (and the runtime you want, e.g. ONNX Runtime, TFLite, or a QNN context binary — the model's docs specify the options).

**Step 10.2.3 —** Copy the compiled artifact to the board (`scp`) and run it through the matching on-device runtime per the model's example.

**How you know it worked:** the model produces sensible outputs on the board (e.g. correct top-1 class for a test image), running on the NPU via the chosen runtime. ✅

> **Important and reassuring fact:** a compiled **QNN context binary is operating-system-agnostic** — the *same* compiled model deploys on Android, Linux, or Windows. So the vision/QNN work you do here is **not** tied to Qualcomm Linux. (This is the same property that makes the Ubuntu migration in Section 12 painless.)

---

## 11. Performance and benchmarks

### 11.1 What's published vs what you should measure

- **Qualcomm's published headline** for this SoC is **Llama 2 13B at ~12 tokens/second**. Treat vendor headline numbers as best-case, on a specific configuration.
- **Measure your own.** Real throughput depends on the model, quantization, context length, your TOPS variant (50 vs 100), thermals, and what else is running. For LLMs, the practical metric is **tokens/second** (and time-to-first-token); `genie-t2t-run` output and AI Hub's profiling jobs both give you timing data.

### 11.2 Use AI Hub profiling for apples-to-apples numbers

**Step 11.2.1 —** When you export with `qai-hub-models`, **don't** pass `--skip-profiling` if you want AI Hub to run the model on its real **IQ9075-AA (100 TOPS) with Qualcomm Linux** cloud device and report latency/throughput. That gives you numbers directly comparable to Qualcomm's.

**How you know it worked:** AI Hub returns a profiling report (per-layer timings, total latency) for your model on the IQ-9075 device. ✅

> **Why staying on Qualcomm Linux matters here:** because AI Hub's reference device runs Qualcomm Linux, keeping your own board on Qualcomm Linux keeps your measured numbers **apples-to-apples** with Qualcomm's published and AI-Hub-reported figures. Different OS/runtime/library versions can shift results and make comparisons misleading.

---

## 12. Graduating to certified Ubuntu 24.04 — LATER, OPTIONAL

Everything above used **Qualcomm Linux** because the AI toolchain is validated against it. Once you're comfortable and your models work, you may *prefer* **certified Ubuntu 24.04 LTS** for everyday development. This section explains when and how — and why switching is low-risk.

### 12.1 Why and when to switch

Consider Ubuntu 24.04 when you want:

- **Developer ergonomics:** `apt` and the entire Ubuntu/Debian package universe.
- **A full desktop** environment (the certified images come in **Server** and **Desktop** variants).
- **Long-term support:** Canonical backs these images with up to **15 years of Ubuntu Pro** maintenance.

Certified Ubuntu 24.04 for Qualcomm (Server and Desktop) reached **general availability on 2025-12-01**, and it rides on the **Qualcomm Linux BSP** (board support package) underneath — so the same low-level hardware enablement is there.

### 12.2 The key reassurance: your model work carries over

> **You do NOT have to recompile your models.** The **QNN context binaries** you compiled via AI Hub are **operating-system-agnostic** — the same compiled artifact runs on Android, Linux, or Windows. Moving from Qualcomm Linux to Ubuntu does **not** invalidate the bundles you built in Sections 8–10.

### 12.3 The honest caveat

The **Genie/QAIRT examples in this guide assume Qualcomm Linux library paths and conventions.** On Ubuntu you may need to **adjust library paths, environment variables, and where the QAIRT `.so` files live** for `genie-t2t-run` to find them. The *model* is fine; the *runtime plumbing around it* may need tweaks. Budget a little time to fix up `LD_LIBRARY_PATH` and package locations.

### 12.4 How to get the certified images

**Step 12.4.1 —** Go to **Canonical's Qualcomm IoT download page** (`ubuntu.com/download/qualcomm-iot`, linked in [Section 15](#15-useful-links)). A **Qualcomm ID login is required** to download.

**Step 12.4.2 —** Download the **Ubuntu 24.04** image (Server or Desktop) for the IQ-9075, and flash it using the **same QDL / EDL procedure** from [Section 5](#5-flashing-qualcomm-linux-with-qdl--primary-path) — the flashing mechanics are identical; only the image differs.

**How you know it worked:** the board boots Ubuntu 24.04; `cat /etc/os-release` shows Ubuntu; `apt` works. Then re-validate one of your model bundles, adjusting library paths per 12.3 if needed. ✅

---

## 13. Where to go next

- **Run multi-model / camera pipelines.** Combine a vision model (Section 10) with the board's 4× MIPI CSI camera inputs for real-time machine-vision demos.
- **Try larger LLMs and longer contexts** now that you understand the export → bundle → deploy loop, watching the memory guidance (12 GB+ / 16 GB+).
- **Profile and optimize:** use AI Hub profiling and experiment with quantization to push tokens/second.
- **Explore the QAIRT SDK samples** for ONNX Runtime / TFLite / QNN to integrate models into your own C++/Python apps.
- **Adopt the Qualcomm Visual Studio Code Extension** (Step 3 of the official Quickstart) — an integrated environment for device setup, coding, debugging, and **flashing binaries** to the IQ-9075. It runs on Ubuntu (or WSL with Ubuntu) and needs extension **v2.0.0 or later**. *Heads-up:* it isn't bundled in the QLI 2.0 RC3 release and is slated for a future release — check the reference guide (linked in [Section 15](#15-useful-links)) for current availability. Once mature, it can replace much of the manual `scp`/`LD_LIBRARY_PATH` dance from Sections 8–9.
- **Read the official IQ-9075 EVK user guide** end-to-end (Section 15) for peripherals this guide didn't cover (CAN-FD, PCIe/M.2, the IMU, etc.).

---

## 14. Glossary

- **SoC (System on Chip):** one chip integrating CPU, GPU, NPU, and more. Here: the Qualcomm Dragonwing IQ-9075 / QCS9075.
- **SoM (System on Module):** a small board carrying the SoC + memory that plugs into a mainboard. Here: the IQ-9075M.
- **EVK (Evaluation Kit):** the full development board (SoM + mainboard + connectors).
- **Kryo:** Qualcomm's CPU core brand. This SoC has 8 Kryo Gold Prime cores up to 2.36 GHz.
- **Adreno:** Qualcomm's GPU brand (Adreno 663 here).
- **Hexagon / HTP (Hexagon Tensor Processor):** Qualcomm's **NPU** — the AI accelerator. This SoC has **two** of them (Hexagon arch v73+).
- **NPU (Neural Processing Unit):** dedicated hardware for running neural networks efficiently.
- **TOPS (Trillions of Operations Per Second):** an AI-compute throughput figure (dense INT8 here). This SoC ships as a 50 TOPS (2 PMIC) or 100 TOPS (4 PMIC) variant.
- **PMIC (Power Management IC):** power-regulation chip; the count (2 vs 4) distinguishes the TOPS variants.
- **EDL (Emergency Download) mode:** a low-level SoC state that waits to receive software over USB; used for flashing. Appears to the host as USB `05c6:9008`.
- **QDL (Qualcomm Device Loader):** the host tool that flashes a board in EDL mode using a firehose programmer + XML partition descriptions.
- **Firehose programmer:** the small `prog_firehose_ddr.elf` program QDL pushes to the board to perform the actual flashing.
- **CDT (Configuration Data Table):** hardware-description data flashed early in the sequence.
- **UFS (Universal Flash Storage):** the board's fast onboard storage (128 GB here).
- **SAIL (Safety Island):** a safety-related image flashed for the IQ-9075/IQ-8275 family.
- **Qualcomm Linux:** Qualcomm's Yocto-based reference Linux distro; the **primary** OS in this guide. Machine name `qcs9075-iq-9075-evk`.
- **QLI:** "Qualcomm Linux" release shorthand (you'll see versions like QLI 2.0 RC3 referenced in the docs).
- **Qdemo:** the GUI sample-app launcher preinstalled on the EVK's Qualcomm Linux, used to run AI/multimedia demos (object detection, pose, multi-camera, etc.) without any host setup.
- **Yocto:** a framework for building custom embedded Linux distributions.
- **BSP (Board Support Package):** the low-level software/drivers that make an OS run on specific hardware.
- **AI Hub:** Qualcomm's cloud service that compiles models for Qualcomm hardware and runs them on real cloud devices. The IQ-9075 cloud device is "IQ9075-AA (100 TOPS) with Qualcomm Linux."
- **`qai-hub` / `qai-hub-models`:** the Python client and model library for AI Hub.
- **QAIRT (Qualcomm AI Runtime):** the on-device AI runtime SDK; aka **Qualcomm AI Engine Direct / QNN**; integrates the older **SNPE**. Installed via QPM3. Requires Python 3.10.
- **QNN (Qualcomm Neural Network) context binary:** a compiled model artifact that is **OS-agnostic** (runs on Android/Linux/Windows).
- **Genie:** QAIRT's on-device **LLM** runtime; CLI `genie-t2t-run`.
- **SNPE (Snapdragon Neural Processing Engine):** Qualcomm's older NN runtime, now integrated into QAIRT.
- **QPM3 (Qualcomm Package Manager 3):** the installer/manager you use to get QDL and the QAIRT SDK.
- **fastRPC:** the mechanism that bridges the CPU and the Hexagon DSP so workloads can be offloaded to the NPU.
- **remoteproc:** the Linux subsystem that manages co-processors (like the DSP that hosts Hexagon NN work).
- **chipset string `qualcomm-qcs9075`:** the identifier you pass to `qai-hub-models` exports to target this board.
- **DMIPS:** an integer-compute benchmark unit (~227K DMIPS for this CPU).

---

## 15. Useful links

> ⚠️ **Many Qualcomm/Canonical pages are JavaScript-rendered apps and several downloads sit behind a Qualcomm ID login and export-control acceptance.** If a link looks "blank" in a simple fetch it's usually still valid — open it in a real browser. Don't expect deep direct-download URLs; you sign in and accept terms on the site.

**The board & EVK**
- IQ-9075 SoC product page: https://www.qualcomm.com/internet-of-things/products/iq9-series/iq-9075
- IQ-9075 EVK developer hardware page: https://www.qualcomm.com/developer/hardware/qualcomm-iq-9075-evaluation-kit-evk
- IQ-9075 EVK Product Brief (kit contents, PDF): https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Qualcomm-Dragonwing-IQ-9075-EVK-Brief.pdf

**Official Quickstart — start here (doc 80-80022-263)**
- IQ-9075 EVK Quickstart (Linux) — landing page: https://docs.qualcomm.com/doc/80-80022-263/topic/iq9-qsg-landing-page.html
- Quickstart Step 1 — Get familiar with the board: https://docs.qualcomm.com/doc/80-80022-263/topic/iq9-get-started.html
- Quickstart Step 2 — Run sample applications (Qdemo): https://docs.qualcomm.com/doc/80-80022-263/topic/iq9-run-sample-applications.html
- Quickstart Step 3 — Develop with the Qualcomm VS Code Extension: https://docs.qualcomm.com/doc/80-80022-263/topic/iq9-develop-an-application.html
- Qualcomm Visual Studio Code Extension — reference guide: https://docs.qualcomm.com/bundle/publicresource/topics/80-79972-1/quick_start.html
- IM SDK reference — example applications: https://docs.qualcomm.com/bundle/publicresource/topics/80-80022-55/example-applications.html

**Official documentation (deeper reference)**
- IQ-9075 EVK user guide (Linux) — introduction: https://docs.qualcomm.com/bundle/publicresource/topics/80-70020-261/iq9-ug-introduction.html
- IQ-9075 EVK user guide — hardware overview: https://docs.qualcomm.com/doc/80-70020-261/topic/iq9-ug-hw-overview.html
- Qualcomm Linux Build Guide — Flash software images (QDL, EDL, CDT, UFS, SAIL): https://docs.qualcomm.com/doc/80-80022-254/topic/flash_images.html
- Install the QAIRT SDK via QPM3: https://docs.qualcomm.com/bundle/publicresource/topics/80-70018-15B/qairt-install.html

**Tools & SDKs (login-gated)**
- Qualcomm Package Manager 3 (QPM3) — gets QDL + QAIRT SDK: https://qpm.qualcomm.com/#/main/tools/details/QPM3

**Qualcomm AI Hub**
- AI Hub — get started: https://aihub.qualcomm.com/get-started
- AI Hub docs — getting started: https://workbench.aihub.qualcomm.com/docs/hub/getting_started.html
- AI Hub docs — release notes (confirms the real IQ9075-AA device runs Qualcomm Linux): https://workbench.aihub.qualcomm.com/docs/hub/release_notes.html
- `qai-hub-models` on GitHub: https://github.com/qualcomm/ai-hub-models
- `qai-hub-models` on PyPI: https://pypi.org/project/qai-hub-models/
- LLM-on-Genie tutorial (Qwen3-4B; Option A & Option B): https://github.com/qualcomm/ai-hub-apps/tree/main/tutorials/llm_on_genie

**Certified Ubuntu (Section 12)**
- Canonical — Ubuntu for Qualcomm IoT downloads: https://ubuntu.com/download/qualcomm-iot
- Canonical blog — Ubuntu on Dragonwing IQ-9075: https://canonical.com/blog/canonical-qualcomm-dragonwing-iq9075

**Community walkthrough (practical flashing incl. driver/udev steps)**
- Edge Impulse — Qualcomm IQ-9075 EVK: https://docs.edgeimpulse.com/hardware/boards/qualcomm-iq9075-evk

---

*This is a community guide and is not affiliated with or endorsed by Qualcomm Technologies, Inc. or Canonical. Commands and links were accurate to the best of the author's knowledge at the time of writing; the ecosystem moves fast, so always cross-check against the official documentation linked above and the docs for your specific board revision. Corrections via issue/PR are welcome.*

---

**TTA 🚀**

**Maintained by [@kylefoxaustin](https://github.com/kylefoxaustin)**
