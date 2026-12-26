"""The same with the object behind the blanks (make_object_streams.py): all of it has to be unpacked to get there."""

from make_object_streams import COUNT, SIZE, document
from pdf import save


def second(n):
    front = b"null "
    head = b"9 0 %d %d " % (n, len(front) + SIZE)
    return head, front, b"<< /ca .5 >>\n", 2, 1


save(document(second, COUNT))
