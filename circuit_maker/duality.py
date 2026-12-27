"""The pair that keeps a circuit alive and lets it die. No model here.

One feeling drives. While it is alive it pulls up its opposite, more slowly, and the
opposite takes away its amplification. Like a synapse: a stage that is not amplified
reaches the next one weaker, until it is too weak to pass. Nothing is switched off:
a find that solves only ends the feeding, and what is left of the drive is spent
reworking that find.
"""
STAY = 0.7                      # what passes to the next round without any fuel
FEED = 0.6                      # what full fuel adds: above 1 in all, it amplifies
HOLD = 0.8                      # how much of the amplification a full brake takes
LEAST = 0.5                     # at least this much always passes: it weakens, it is never cut
PULL = 0.12                     # how fast the drive pulls its opposite up
FLOOR = 0.2                     # weaker than this it does not pass to the next round


class Pair:
    def __init__(self, drive=1.0, brake=0.0):
        self.drive, self.brake, self.fed = drive, brake, True

    def step(self, fuel, brake=0.0, found=False):
        """One round. fuel: 0 to 1. brake: what the round itself adds to the opposite;
        below zero it slows the brake, never more than by half, so that it always comes."""
        self.fed = self.fed and not found
        passes = STAY + (FEED * min(1.0, max(0.0, fuel)) if self.fed else 0)
        pull = max(PULL / 2, PULL + brake) * self.drive
        self.drive = min(1.0, self.drive * max(LEAST, passes * (1 - HOLD * self.brake)))
        self.brake += min(1.0, pull) * (1 - self.brake)

    def alive(self):
        return self.drive >= FLOOR


def life(fuel, brake=lambda n: 0.0, found=None, drive=1.0, start=0.0, most=1000):
    """The drive and the brake round by round, until it dies."""
    p, out = Pair(drive, start), []
    while p.alive() and len(out) < most:
        out.append((round(p.drive, 3), round(p.brake, 3)))
        p.step(fuel(len(out)), brake(len(out)), found is not None and len(out) >= found)
    return out


def longest():
    """No fuel makes it live longer than this many rounds. The brake grows at least by
    PULL / 2 of the drive each round; past `half`, even full fuel shrinks the drive."""
    from math import ceil, log
    half = (1 - 0.9 / (STAY + FEED)) / HOLD                 # there each round keeps at most 0.9
    return ceil(log(1 - half) / log(1 - PULL / 2 * FLOOR)) + ceil(log(FLOOR) / log(0.9))


if __name__ == "__main__":
    for what, l in (("nothing found", life(lambda n: 0)), ("half fuel", life(lambda n: .5)), ("full fuel all the time", life(lambda n: 1)),
                    ("full fuel, solved at round 3", life(lambda n: 1, found=3)), ("one find at round 2", life(lambda n: n == 2)),
                    ("brake as fast as the drive", life(lambda n: 1, lambda n: .9))):
        print("%-30s %2d rounds  %s" % (what, len(l), " ".join("%.2f/%.2f" % x for x in l[:14])))
    print("never more than", longest())
