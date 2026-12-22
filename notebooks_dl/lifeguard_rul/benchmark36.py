"""Reproduce Notebook 36 from saved Notebook 35 and local archives."""
from . import voltage36, stability36, deep36, thermal36, robust36, normalize36, verify36, replay36
from . import benchmark33 as b


def run():
    shallow=voltage36.extract()
    voltage36.run(shallow)
    stability36.run(shallow)
    deep36.run()
    sensors=b.sensors33.build()
    thermal36.run(sensors)
    robust36.run(sensors)
    normalize36.run(sensors=sensors)
    verify36.run()
    replay36.run()


if __name__=='__main__':
    run()
