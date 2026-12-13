name, step, x = "a", 1, (1,)
a = "%s_%d.state" % (name, step)
b = "Saved %s" % name
c = "%s" % x
d = "%(n)s" % {"n": name}
e = "%.4f (%s)" % (step, name)
