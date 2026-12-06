class Solution:
    def canFinish(self, numCourses: int, prerequisites: list[list[int]]) -> bool:
        # Map each course to the courses it depends on
        prereqs = {c: [] for c in range(numCourses)}
        for course, pre in prerequisites:
            prereqs[course].append(pre)

        visiting = set()   # courses on the current recursion path
        done = set()       # courses already confirmed takeable

        def check_course(crs: int) -> bool:
            if crs in done:
                return True
            if crs in visiting:      # we looped back: cycle
                return False

            visiting.add(crs)
            for pre in prereqs[crs]:
                if not check_course(pre):
                    return False
            visiting.remove(crs)

            done.add(crs)            # memoize so we never re-check it
            return True

        for crs in range(numCourses):
            if not check_course(crs):
                return False
        return True