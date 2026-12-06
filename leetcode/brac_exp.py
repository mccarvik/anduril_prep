class Solution:
    def expand(self, s: str) -> list[str]:
        words = []
        
        def next_letter(front, left):
            while left and left[0] != '{':
                front += left[0]
                left = left[1:]
            
            if not left:
                return [front]

            close = left.index('}')
            choices = sorted(left[1:close].split(','))
            rest = left[close+1:]

            words = []
            for c in choices:
                words.extend(next_letter(front+c, rest))
            return words

        return next_letter("", s)
        # shouldnt need to sort, should already be good

        