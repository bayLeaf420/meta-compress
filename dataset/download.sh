#!/usr/bin/env bash
# Download training corpora into $ROOT (default: inputs/data/). Run inside tmux.
#
#   preprocess/download.sh div2k flickr2k clic2020 flicker2w openimages imagenet
#
# Needs: aria2 unzip unrar tar, plus awscli (openimages), gdown (flicker2w),
# huggingface_hub[cli] (imagenet, gated: run `hf auth login` first).

set -euo pipefail
# 'set': displays names of shell variables and functions
# -e: Exit immediately if anything returns non-zero status.
# -u: Treat unset variables and parameters as an error
# -o: Set option corresponding to 'option-name'. 'pipefail' here.
# 'pipefail': If set, return value of pipeline is the return value of the last command to exit with non-zero status. 0 if everything executed succesfully.
# "Pipeline" is a series of shell commands.

ROOT="${ROOT:-inputs/data}"
# ROOT is declared as a parameter (imagine c++ 'const string') by "${ROOT}". Whenever ROOT = "my_dir" is passed, $ROOT or ${ROOT} extracts the value in the const 'variable' named 'ROOT'. Basically dereferencing a pointer.
# -inputs/data: Creats default value of ROOT as the string "inputs/data".

mkdir -p "$ROOT"
# -p flag to mkdir allows creating whole paths at once. Basically calling mkdir animals/cats/siamese fails if 'animals/' and 'cats/' directories don't exist. But -p lets mkdir create the two parent directories as well. Remember: relative paths still apply here.

cd "$ROOT"
# Obvious: cd into the ROOT directory in which we will be installing the data.
if command -v aria2c >/dev/null 2>&1; then
    get() { aria2c -c -x 8 -s 8 "$1"; }   # -c resumes a partial file
else
    get() { wget -c --tries=5 "$1"; }     # -c also resumes
fi

if command -v unzip >/dev/null 2>&1; then
    unz() { mkdir -p "${2:-.}"; unzip -qn "$1" -d "${2:-.}"; }
else
    unz() { mkdir -p "${2:-.}"; python3 -m zipfile -e "$1" "${2:-.}"; }
fi
# 'aria2c' is a CLI utility for downloading files from HTTP, FTP, SFTP, BitTorrent and Metalink.
# '-c' continues downloading a partially downloaded file. Used to resume a download started by web browser or another programme.
# -x == '--max-connection-per-server'=<NUM> here '8' is the maximum number of connections to the server the data is downloaded from.
# multiple connections means parallely download parts. One connection sends a stream of 'packets' => 2 send 2 streams parallely.
# -s == --split=<N>: Download a file using 'N' connections. If multiple URI (superset of URL) are given use first N. Here 8.
# "$1" is equivalent to the first command line argument. Here '$1' has to be a URL which aria2c will use for downloading.

div2k() {  # 800 images, 3.3 GB
    get https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
    # aria2c will download from this given URL
    unzip -qn DIV2K_train_HR.zip
    # 'unzip': obviously unzips. '-q': perform ops quietly. '-n': Never overwrite existing files.
}

flickr2k() {  # 2650 images, 11 GB; the tar also holds LR copies we do not want
    get https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar
    tar xf Flickr2K.tar
    # tar is an archiving utility
    # '-x': extract files from an archive.
    # '-f' == --file=ARCHIVE. States which archive file to be used by passing as arg.
    rm -rf Flickr2K/Flickr2K_LR_* Flickr2K/Flickr2K_train_LR_*
    # Remove 'Low Resolution' subset of Flickr2K
}

clic2020() {  # ~1600 images, 5.7 GB
    for split in professional mobile; do
        # bash for loop: for i in {1..5}; <command> done.
        get "https://data.vision.ee.ethz.ch/cvl/clic/${split}_train_2020.zip"
        unzip -qn "${split}_train_2020.zip" -d "clic2020_${split}_train"
    done
}

flicker2w() {  # 20745 images, 4.8 GB; Google Drive throttles this one
    gdown 1EK04NO6o3zbcFv5G-vtPDEkPB1dWblEF -O flicker_2W_images.rar
    # gdown downloads from google drive (bottleneck). Long string is the Drive file ID. -O sets output filename.
    unrar x -o- flicker_2W_images.rar
}

openimages() {  # Open Images V7 validation: 41620 images, 12 GB
    aws s3 --no-sign-request cp s3://open-images-dataset/tar/validation.tar.gz .
    # s3 is CLI to download from AWS server.
    # 'cp' basically copy from one dir to another.
    # --no-sign-request is an option passed to cp letting us not sign in (I think).
    # aws s3 cp filename . copies 'filename' to CWD.
    mkdir -p openimages-val
    # make directory to extract openimages.
    tar xzf validation.tar.gz -C openimages-val
    # -z filters archive through gzip, basically extracts zip files only, doesn't touch non zip files in archive.
    # -f same thing.
    # -C eq to --directory=DIR, change directory to passed arg before performing any ops.
}

imagenet() {  # ImageNet-1k validation: 50000 images, 6.4 GB, gated on HF
    HF_HUB_ENABLE_HF_TRANSFER=1 hf download timm/imagenet-1k-wds \
        --repo-type dataset --include "*validation*" --local-dir imagenet-val-wds
    # HF_HUB_ENABLE_TRANSFER is a deprecated environment variable. Not HF Hub goes through 'xet' backend or wtvr. Use hf-xet. hf_transfer cannot be used anymore.
    mkdir -p imagenet-val
    for shard in imagenet-val-wds/*validation*.tar; do tar xf "$shard" -C imagenet-val; done
}

[ $# -gt 0 ] || { sed -n '2,8p' "$0"; exit 1; }
# [] is alias for 'test' builtin command which evaluates boolean expression. Eg [-f file.txt] is test -f file.txt, returns True if file.txt exists.
# $# returns the number of positional parameters in script (?)
# test -gt means 'greater than'. Checks if there are > 0 total parameters passed.
# || is OR operator: command1 || command2 executes command2 only if command1 fails.
# 'sed': stream editor for filtering and transforming text.
# '-n': eq to --quiet, --silent. Suppresses auto-printing of "pattern space" wtvr that is.
# '2, 8p' prints the lines 2 through 8 of a file. '$0' is just path of script itself. It will print lines 2 through 8, which are the lines giving instructions at the top.
# exit 1: fail, due to the set -euo pipefail if this fails then nothing runs, i.e. $# -gt 0 HAS to return 0 for download to happen, pass args.
for dataset in "$@"; do "$dataset"; done
# $@ passes all of the current scripts commands to a new shell instance. for loop makes it so that 'dataset' denotes one command, every command is sequentially executed and datasets downloaded.
#
# LOOKS FINE.
