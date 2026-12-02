import argparse
import sys

import numpy as np

from predict import predict, SURFACE_ENERGY


def main():
    parser = argparse.ArgumentParser(description="HT-FBR potential energy surface")
    parser.add_argument("mode", type=str, choices=["predict"],
                        help="Choose the mode to the model. Options: 'predict'")
    parser.add_argument("surface", type=int, choices=list(SURFACE_ENERGY), help="The surface to be tested")
    parser.add_argument("pretrain", type=str,
                        help="The path of pretrained model to be tested (saved by btree.save() or tensor.optim.save())")
    parser.add_argument(
        "coef",
        type=float,
        nargs="+",
        help="Coefficient of the HT-FBR, must be 12D"
    )

    args = parser.parse_args()
    if len(args.coef) != 12:
        parser.error(f"len(coef) should be 12, given {len(args.coef)}")

    coef = np.array(args.coef).reshape((1, -1))

    if args.mode == "predict":
        prediction = predict(args.surface, args.pretrain, coef)
        print(float(prediction[0, 0]))
        sys.exit(0)


if __name__ == "__main__":
    main()
