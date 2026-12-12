#!/usr/bin/env bash
# setup up data structure for YOLO training.
# 1-create the base for YOLO data (defailt /content/nrec/yolo)
# 2 copy the baseline images from google drive (selected.zip)
#   2.1 unzip the selected.zip. unzipped is already YOLO structure
#   2.2 move train/val/test images and label to the base directory default: /content/nrec/yolo)
# 3- copy occluded set zip from google drive
#   3.1 unzip
#   3.2 move the images/label for the train/test/val splits to the dir in 1)


###############################################################
#  Pre-requisites
#  mount google drive in colab default: /content/drive
#########################################################
set -euo pipefail

# ---- Configuration (override any of these with environment variables) -------
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/AgriImages/NREC}"
DRIVE_BASE_DATA_DIR="$DRIVE_ROOT/selected_apples"
BASE_DATA_ZIP="selected.zip"
OCCLUDED_DATA_DIR="$DRIVE_ROOT/occlusions"
OCCLUDED_DATA_ZIP="occluded1.zip"

########################################
# should be fine for colab
WORK_DIR="${WORK_DIR:-/content}"
YOLO_DATA_DIR=$WORK_DIR/nrec/yolo

function create_base_dir() {
    echo "Creating base dir $WORK_DIR/nrec/yolo"
    mkdir -p $YOLO_DATA_DIR
}

function copy_and_unzip_base_dataset() {
    rm -rf $WORK_DIR/nrec/yolo_base_tmp

    mkdir -p $WORK_DIR/nrec/yolo_base_tmp
    echo "Copy $DRIVE_BASE_DATA_DIR/$BASE_DATA_ZIP to $WORK_DIR/nrec/yolo_base_tmp"
    cp $DRIVE_BASE_DATA_DIR/$BASE_DATA_ZIP $WORK_DIR/nrec/yolo_base_tmp
    cd $WORK_DIR/nrec/yolo_base_tmp/
    echo "unzip $BASE_DATA_ZIP"
    unzip -q $BASE_DATA_ZIP

}

move_base_set_to_base_dir() {
    # moce data to $YOLO_DATA_DIR

    NAME=`echo $BASE_DATA_ZIP|cut -d'.' -f1`
    echo "Move $WORK_DIR/nrec/yolo_base_tmp/$NAME/* to $YOLO_DATA_DIR"
    mv $WORK_DIR/nrec/yolo_base_tmp/$NAME/images $YOLO_DATA_DIR
    mv $WORK_DIR/nrec/yolo_base_tmp/$NAME/labels $YOLO_DATA_DIR

    echo "remove $WORK_DIR/nrec/yolo_base_tmp/"

    rm -rf $WORK_DIR/nrec/yolo_base_tmp/

}

copy_occluded() {
    mkdir -p $WORK_DIR/nrec/yolo_occluded_tmp
    echo "Copy $OCCLUDED_DATA_DIR/$OCCLUDED_DATA_ZIP to $WORK_DIR/nrec/yolo_occluded_tmp"
    cp $OCCLUDED_DATA_DIR/$OCCLUDED_DATA_ZIP $WORK_DIR/nrec/yolo_occluded_tmp
    cd $WORK_DIR/nrec/yolo_occluded_tmp/
    echo "unzip $OCCLUDED_DATA_ZIP"
    unzip -q $OCCLUDED_DATA_ZIP
}

move_occ_to_base_dir() {
    splits=("train" "val" "test")

    cd $WORK_DIR/nrec/yolo_occluded_tmp/
    NAME=`echo $OCCLUDED_DATA_ZIP|cut -d'.' -f1`

    for split in ${splits[@]}; do
        if [ -d $NAME/"images"/$split ]; then
            echo "move $NAME/"images"/$split/ to $YOLO_DATA_DIR/"images"/$split"
            before=$(count_png "$YOLO_DATA_DIR/images/$split")
            find "$NAME/images/$split" -mindepth 1 -maxdepth 1 -exec mv -t "$YOLO_DATA_DIR/images/$split/" {} +
            after=$(count_png "$YOLO_DATA_DIR/images/$split")

            echo "move $NAME/"labels"/$split/ to $YOLO_DATA_DIR/"labels"/$split"
            find "$NAME/labels/$split" -mindepth 1 -maxdepth 1 -exec mv -t "$YOLO_DATA_DIR/labels/$split/" {} +
            echo "Images for split $split BEFORE=$before and AFTER=$after"
        else
            echo "$NAME/"images"/$split does not exist... skipping"
        fi
    done

    cd $WORK_DIR
    rm -rf $WORK_DIR/nrec/yolo_occluded_tmp

}


#move_base_data_to_base_dir
main() {
    create_base_dir
    copy_and_unzip_base_dataset
    move_base_set_to_base_dir
    copy_occluded
    move_occ_to_base_dir
}

main "$@"