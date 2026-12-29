set -eo pipefail

target_folder=/tmp/nvflare/datasets/MSD
mkdir -p ${target_folder}/Image
mkdir -p ${target_folder}/Mask

source_folder=/tmp/nvflare/datasets/MSD/Raw/Task05_Prostate
find ${source_folder}/imagesTr -mindepth 1 -maxdepth 1 -type f | while read case; do
  case=$(basename "${case}")
  case="${case%.*.*}"
  
  # Skip the ._prostate_04 case
  if [ "${case}" = "._prostate_04" ]; then
    echo "Skipping ${case}"
    continue
  fi
  
  echo ${case}

  img_path=${source_folder}/imagesTr/${case}.nii.gz
  "${PYTHON:-python3}" utils/image_channel_select.py --input_path ${img_path} --output_path ${target_folder}/Image/${case}.nii.gz
  msk_path=${source_folder}/labelsTr/${case}.nii.gz
  "${PYTHON:-python3}" utils/label_threshold.py --input_path ${msk_path} --output_path ${target_folder}/Mask/${case}.nii.gz
done
