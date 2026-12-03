"""Run with 'abaqus python'. Keep this file independent of project packages."""
import csv
import sys
from odbAccess import openOdb
from abaqusConstants import INTEGRATION_POINT


def key(value):
    return value.instance.name, value.elementLabel, value.integrationPoint


def field_data(value):
    try:
        return value.data
    except Exception:
        return value.dataDouble


def main():
    odb = openOdb(path=sys.argv[1], readOnly=True)
    try:
        step = odb.steps["LOAD"]
        if not step.frames or abs(step.frames[-1].frameValue - 1.0) > 1e-8:
            raise ValueError("The ODB did not reach the end of LOAD")
        with open(sys.argv[2], "w") as file:
            output = csv.writer(file, lineterminator="\n")
            labels = ("S11", "S22", "S33", "S12", "S13", "S23")
            output.writerow(("time",) + labels)
            for frame in step.frames:
                fields = frame.fieldOutputs
                if "S" not in fields or "IVOL" not in fields:
                    if frame.frameValue == 0:
                        output.writerow([0.0]*7)
                        continue
                    raise ValueError("S and IVOL must both be present in the ODB")
                stress = fields["S"].getSubset(position=INTEGRATION_POINT)
                volume = fields["IVOL"].getSubset(position=INTEGRATION_POINT)
                order = [list(stress.componentLabels).index(label) for label in labels]
                weights = dict((key(v), field_data(v)) for v in volume.values)
                total = 0.0
                sums = [0.0]*6
                for v in stress.values:
                    weight = weights.pop(key(v))
                    total += weight
                    values = field_data(v)
                    for i, index in enumerate(order):
                        sums[i] += weight*values[index]
                if weights or total <= 0:
                    raise ValueError("S and IVOL integration-point sets do not match")
                output.writerow([frame.frameValue] + [v/total for v in sums])
    finally:
        odb.close()


if __name__ == "__main__":
    main()
